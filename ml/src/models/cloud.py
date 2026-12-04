"""Cloud ladder models (PHASE1_SPEC sec 2): C1, C2 (3.2 kHz arm) and C-W / C-W-B5 (13.333 kHz V2 arm).
Accelerometer only (phase current is C3).

Branches, each -> a 128-d embedding per window:
  s     : the Edge's own S (2, 128) through the C1 1D-ResNet trunk ([32,64,96,128], 1 block per stage;
          spec deviation recorded in sec 2: 1 block matches the ~250K C1 / ~600K C2 size estimates).
  raw   : the full raw window, z-scored per window inside forward() (gain-invariant), WDCNN-style
          1D-ResNet; mean + max over time. Stem k=32/s=4 at 3.2 kHz (1024), k=64/s=16 at 13.333 kHz (4096).
  stft  : GPU log-STFT of the z-scored window -> 2D CNN [16,32,64,128]; mean over time, 4 frequency
          positions. n_fft 128 / hop 16 -> (65, 65) at 3.2 kHz; n_fft 512 / hop 64 -> (257, 65) at 13.333 kHz.
  rms   : optional z(log vib_rms) scalar (C1, C2 per spec), concatenated to the fused embedding.
Gain invariance holds for raw and stft only. The V2 S is gain-invariant; the frozen 3.2 kHz S (log1p) and
the rms scalar are not.

Burst variant (CW-B<k>): the same per-window encoder on k consecutive non-overlapping windows of one file,
embeddings mean-pooled before the head. Inputs: raw (B, k, L), S (B, k, 2, 128), z (B, k, 1) or None.
"""
import torch
import torch.nn as nn

_WB = dict(arm="v2", branches=("s", "raw", "stft"), n_fft=512, hop=64, stem_k=64, stem_s=16, use_rms=False)
_3K = dict(arm="3k2", burst=1, n_fft=128, hop=16, stem_k=32, stem_s=4, use_rms=True)
CLOUD_MODELS = {
    "CW": dict(_WB, burst=1),
    "CW-B5": dict(_WB, burst=5),
    "C1": dict(_3K, branches=("s",)),                 # capacity
    "C2": dict(_3K, branches=("s", "raw", "stft")),   # + representation
}
EMB = 128


def burst_of(name: str) -> int:
    return CLOUD_MODELS[name]["burst"]


class Res1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm1d(c_out), nn.ReLU(inplace=True),
            nn.Conv1d(c_out, c_out, 3, 1, 1, bias=False), nn.BatchNorm1d(c_out))
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else nn.Sequential(
            nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


def resnet1d(c_in: int, stem: nn.Module, widths=(32, 64, 96, 128), blocks: int = 2) -> nn.Sequential:
    layers, c = [stem], widths[0]
    for i, w in enumerate(widths):
        for j in range(blocks):
            layers.append(Res1d(c, w, 2 if (j == 0 and i > 0) else 1))
            c = w
    return nn.Sequential(*layers)


def conv2d_block(c_in: int, c_out: int) -> list:
    return [nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2)]


class CloudNet(nn.Module):
    def __init__(self, burst: int = 1, dropout: float = 0.3, branches=("s", "raw", "stft"), n_fft: int = 512,
                 hop: int = 64, stem_k: int = 64, stem_s: int = 16, use_rms: bool = False, arm: str = None):
        super().__init__()
        assert set(branches) <= {"s", "raw", "stft"} and "s" in branches, branches
        self.burst, self.branches, self.n_fft, self.hop, self.use_rms = burst, tuple(branches), n_fft, hop, use_rms
        # (module creation order is kept from the original C-W so its init and state-dict keys are unchanged)
        self.s_net = resnet1d(2, nn.Sequential(nn.Conv1d(2, 32, 7, 1, 3, bias=False), nn.BatchNorm1d(32),
                                               nn.ReLU(inplace=True)), blocks=1)
        self.s_pool = nn.AvgPool1d(4)                   # (128, 16) -> 4 frequency positions
        self.s_fc = nn.Linear(128 * 4, EMB)
        if "raw" in branches:
            self.raw_net = resnet1d(1, nn.Sequential(
                nn.Conv1d(1, 32, stem_k, stem_s, (stem_k - stem_s) // 2, bias=False), nn.BatchNorm1d(32),
                nn.ReLU(inplace=True)), blocks=1)
            self.raw_fc = nn.Linear(128 * 2, EMB)
        if "stft" in branches:
            self.stft_net = nn.Sequential(*conv2d_block(1, 16), *conv2d_block(16, 32), *conv2d_block(32, 64),
                                          *conv2d_block(64, 128))
            self.stft_fc = nn.Linear(128 * 4, EMB)
            self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(len(self.branches) * EMB + int(use_rms), EMB)
        self.head = nn.Linear(EMB, 3)

    def log_stft(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            spec = torch.stft(x.float(), self.n_fft, self.hop, window=self.window, center=True, return_complex=True)
            return torch.log(spec.real ** 2 + spec.imag ** 2 + 1e-7)

    def encode(self, raw: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """Per-window embedding. raw (N, L), S (N, 2, 128) -> (N, n_branches * EMB)."""
        hs = [self.s_fc(self.s_pool(self.s_net(S)).flatten(1))]
        if len(self.branches) > 1:
            raw = raw - raw.mean(dim=1, keepdim=True)
            raw = raw / (raw.std(dim=1, keepdim=True) + 1e-6)  # gain invariance
        if "raw" in self.branches:
            r = self.raw_net(raw[:, None])
            hs.append(self.raw_fc(torch.cat([r.mean(-1), r.amax(-1)], dim=1)))
        if "stft" in self.branches:
            st = self.stft_net(self.log_stft(raw)[:, None]).mean(-1)  # (N, 128, F')
            hs.append(self.stft_fc(nn.functional.adaptive_avg_pool1d(st, 4).flatten(1)))
        return torch.relu(torch.cat(hs, dim=1))

    def features(self, raw: torch.Tensor, S: torch.Tensor, z: torch.Tensor = None) -> torch.Tensor:
        """Penultimate features (input of the final Linear). raw (B, k, L), S (B, k, 2, 128), z (B, k, 1)."""
        B, k = S.shape[:2]
        assert k == self.burst, f"model expects bursts of {self.burst}, got {k}"
        assert (z is not None) == self.use_rms, f"z must be given iff use_rms={self.use_rms}"
        e = self.encode(raw.reshape(B * k, -1), S.reshape(B * k, *S.shape[2:]))
        if self.use_rms:
            e = torch.cat([e, z.reshape(B * k, 1).to(e.dtype)], dim=1)
        e = e.reshape(B, k, -1).mean(1)
        return self.drop(torch.relu(self.fc(self.drop(e))))

    def forward(self, raw: torch.Tensor, S: torch.Tensor, z: torch.Tensor = None) -> torch.Tensor:
        return self.head(self.features(raw, S, z))


CloudWideband = CloudNet  # backward-compatible name


def build_cloud(name: str, dropout: float = 0.3) -> CloudNet:
    if name not in CLOUD_MODELS:
        raise ValueError(f"Unknown cloud model {name!r}; choose from {tuple(CLOUD_MODELS)}")
    return CloudNet(dropout=dropout, **CLOUD_MODELS[name])


def augment_raw(raw: torch.Tensor, gen: torch.Generator, aug: dict) -> torch.Tensor:
    """Train only, per window: polarity flip (p), additive Gaussian noise at SNR ~ U[lo, hi] dB."""
    shape, dev = raw.shape, raw.device
    x = raw.reshape(-1, shape[-1])
    flip = torch.rand(len(x), 1, generator=gen, device=dev) < aug["polarity_p"]
    x = torch.where(flip, -x, x)
    lo, hi = aug["snr_db"]
    snr = lo + (hi - lo) * torch.rand(len(x), 1, generator=gen, device=dev)
    sd = x.std(dim=1, keepdim=True) * 10.0 ** (-snr / 20.0)
    x = x + torch.randn(x.shape, generator=gen, device=dev) * sd
    return x.reshape(shape)
