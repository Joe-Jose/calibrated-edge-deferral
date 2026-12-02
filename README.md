# Calibrated Cost-Aware Inference Deferral for Edge AI

Hybrid ESP32-S3 + GPU (RTX 3080) rotating machinery fault diagnosis using temperature-calibrated probabilities and asymmetric Bayes risk deferral.

## Structure
- `data/`: Paderborn University bearing dataset (`raw/` and 3200 Hz anti-aliased `processed/` splits).
- `ml/`: Feature extraction, QAT INT8 edge models, deep cloud models, calibration, and C-header export.
- `firmware/`: PlatformIO C++ firmware for ESP32-S3 (`esp-dsp` + TFLite Micro + INA219 power logging).
- `cloud/`: FastAPI + PyTorch CUDA inference node.
- `dashboard/`: React + Vite + Plotly real-time telemetry workbench.
