"""ESP32-S3 edge models (TFLite-Micro allow-list only). Input S (B, 2, 128), z (B, 1)."""
import torch
import torch.nn as nn

ALLOWED_OPS = (nn.Conv1d, nn.BatchNorm1d, nn.ReLU, nn.MaxPool1d, nn.AvgPool1d, nn.Linear, nn.Dropout)
MAX_PARAMS = 30_000
MODEL_NAMES = ("E1", "E1-noRMS", "E0")


def _block(c_in: int, c_out: int, k: int) -> list:
    return [nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out), nn.ReLU()]


class EdgeNet(nn.Module):
    """backbone -> flatten -> dropout -> [concat z] -> linear. flatten/cat map to RESHAPE/CONCATENATION."""

    def __init__(self, backbone: nn.Sequential, n_flat: int, use_rms: bool, dropout: float = 0.3):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(dropout)
        self.use_rms = use_rms
        self.head = nn.Linear(n_flat + int(use_rms), 3)

    def features(self, S: torch.Tensor, z: torch.Tensor = None) -> torch.Tensor:
        """Penultimate features = the input of the final Linear."""
        h = self.drop(self.backbone(S).flatten(1))
        return torch.cat([h, z], dim=1) if self.use_rms else h

    def forward(self, S: torch.Tensor, z: torch.Tensor = None) -> torch.Tensor:
        return self.head(self.features(S, z))


def build_model(name: str, dropout: float = 0.3) -> EdgeNet:
    if name in ("E1", "E1-noRMS"):  # EdgeSpecCNN
        backbone = nn.Sequential(
            *_block(2, 16, 7), nn.MaxPool1d(2),    # (16, 64)
            *_block(16, 32, 5), nn.MaxPool1d(2),   # (32, 32)
            *_block(32, 48, 3), nn.MaxPool1d(2),   # (48, 16)
            *_block(48, 64, 3), nn.AvgPool1d(4),   # (64, 4): keeps coarse frequency location
        )
        return EdgeNet(backbone, 256, use_rms=name == "E1", dropout=dropout)
    if name == "E0":  # Step-1 SpecCNN replica on the frozen 128-bin S
        backbone = nn.Sequential(
            *_block(2, 16, 7), nn.MaxPool1d(2),    # (16, 64)
            *_block(16, 32, 5), nn.MaxPool1d(2),   # (32, 32)
            *_block(32, 64, 3), nn.AvgPool1d(8),   # (64, 4)
        )
        return EdgeNet(backbone, 256, use_rms=False, dropout=dropout)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def inspect_model(model: nn.Module) -> dict:
    """Raises if a module is off the allow-list or params >= 30K.

    Checks modules only: functional ops in forward() are not seen.
    """
    ops = []
    for m in model.modules():
        if m is model or type(m) is nn.Sequential:
            continue
        if type(m) not in ALLOWED_OPS:
            raise ValueError(f"Op not on the TFLite-Micro allow-list: {type(m).__name__}")
        ops.append(type(m).__name__)
    n_params = sum(p.numel() for p in model.parameters())
    if n_params >= MAX_PARAMS:
        raise ValueError(f"{n_params} params >= {MAX_PARAMS}")
    return {"n_params": n_params, "ops": sorted(set(ops))}
