"""INT8 post-training-quantization simulation of the E1-noRMS Edge (PHASE1_SPEC sec 4.6, amended 2026-12-04).

TFLite-Micro INT8 scheme, simulated with fake-quant in float on CPU:
  weights  : per-output-channel symmetric INT8, zero-point 0, range [-127, 127]; BN folded into the conv first.
  bias     : INT32 with scale s_in * s_w (per output channel).
  activations: per-tensor asymmetric INT8 in [-128, 127]; ranges = min/max over the windows passed to
             calibrate() (the fold-training windows), never anything else.
Requantization points: input S, each conv+BN+ReLU output (MaxPool reuses its input scale), AvgPool output
(= flattened penultimate), Linear output (INT8 logits, dequantized).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fold_bn(conv: nn.Conv1d, bn: nn.BatchNorm1d) -> tuple:
    g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * g[:, None, None]
    b0 = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    b = b0 - bn.running_mean
    return w.detach(), (b * g + bn.bias).detach()


def quant_weight(w: torch.Tensor) -> tuple:
    """Per-output-channel symmetric INT8: returns (dequantized weight, scale per channel, int weights)."""
    flat = w.reshape(w.shape[0], -1)
    s = flat.abs().amax(1).clamp(min=1e-12) / 127.0
    q = torch.clamp(torch.round(flat / s[:, None]), -127, 127)
    return (q * s[:, None]).reshape(w.shape), s, q.reshape(w.shape)


def quant_bias(b: torch.Tensor, s_in: float, s_w: torch.Tensor) -> tuple:
    s = s_in * s_w
    q = torch.round(b / s).clamp(-(2 ** 31), 2 ** 31 - 1)
    return q * s, q


def act_qparams(lo: float, hi: float) -> tuple:
    """Per-tensor asymmetric INT8 (scale, zero_point); the range always contains 0, as in TFLite."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    s = max(hi - lo, 1e-12) / 255.0
    zp = int(np.clip(round(-128 - lo / s), -128, 127))
    return s, zp


def fake_quant(x: torch.Tensor, s: float, zp: int) -> torch.Tensor:
    return (torch.clamp(torch.round(x / s) + zp, -128, 127) - zp) * s


class Int8Edge:
    """E1-noRMS with BN folded, INT8 weights/bias and per-tensor activation fake-quant."""

    def __init__(self, model: nn.Module):
        mods = list(model.backbone)
        self.blocks = []  # (conv, folded w, folded b, pool)
        i = 0
        while i < len(mods):
            conv, bn, relu, pool = mods[i : i + 4]
            assert isinstance(conv, nn.Conv1d) and isinstance(bn, nn.BatchNorm1d) and isinstance(relu, nn.ReLU)
            w, b = fold_bn(conv, bn)
            self.blocks.append((conv, w, b, pool))
            i += 4
        self.head = model.head
        assert not model.use_rms, "PTQ-sim is defined for E1-noRMS (no scalar input)"
        self.ranges = None

    @torch.no_grad()
    def _float_points(self, S: torch.Tensor) -> list:
        """Float activations at every requantization point (folded BN, no quantization)."""
        pts, x = [S], S
        for conv, w, b, pool in self.blocks:
            x = F.relu(F.conv1d(x, w, b, padding=conv.padding))
            if isinstance(pool, nn.AvgPool1d):
                pts.append(x)          # conv+ReLU output (requantized before AvgPool)
                x = pool(x)
            else:
                x = pool(x)            # MaxPool keeps the scale of its input
            pts.append(x)
        x = x.flatten(1)
        pts.append(self.head(x))
        return pts

    @torch.no_grad()
    def float_logits(self, S: torch.Tensor) -> np.ndarray:
        return self._float_points(S)[-1].numpy()

    @torch.no_grad()
    def calibrate(self, S: torch.Tensor, batch: int = 2048) -> "Int8Edge":
        lo, hi = None, None
        for i in range(0, len(S), batch):
            pts = self._float_points(S[i : i + batch])
            mins = [float(p.min()) for p in pts]
            maxs = [float(p.max()) for p in pts]
            lo = mins if lo is None else [min(a, c) for a, c in zip(lo, mins)]
            hi = maxs if hi is None else [max(a, c) for a, c in zip(hi, maxs)]
        self.ranges = list(zip(lo, hi))
        self.qp = [act_qparams(a, c) for a, c in self.ranges]
        self.n_calib = len(S)
        return self

    @torch.no_grad()
    def forward(self, S: torch.Tensor) -> tuple:
        """(dequantized INT8 logits, dequantized INT8 penultimate features)."""
        assert self.ranges is not None, "calibrate() first"
        qp = iter(self.qp)
        s_in, zp = next(qp)
        x = fake_quant(S, s_in, zp)
        for conv, w, b, pool in self.blocks:
            wq, s_w, _ = quant_weight(w)
            bq, _ = quant_bias(b, s_in, s_w)
            x = F.relu(F.conv1d(x, wq, bq, padding=conv.padding))
            if isinstance(pool, nn.AvgPool1d):
                s_in, zp = next(qp)
                x = pool(fake_quant(x, s_in, zp))
            else:
                x = pool(x)
            s_in, zp = next(qp)
            x = fake_quant(x, s_in, zp)
        feats = x.flatten(1)
        wq, s_w, _ = quant_weight(self.head.weight.detach())
        bq, _ = quant_bias(self.head.bias.detach(), s_in, s_w)
        s_out, zp = next(qp)
        logits = fake_quant(F.linear(feats, wq, bq), s_out, zp)
        return logits.numpy(), feats.numpy()
