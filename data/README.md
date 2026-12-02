# Dataset Setup (Paderborn University)

1. Download the Paderborn University Bearing Dataset (`KAt-DataCenter`).
2. Extract bearing folders (`K001`..`K006`, `KA04`, `KA15`, `KA16`, `KA22`, `KA30`, `KI04`, `KI14`, `KI16`, `KI17`, `KI18`, `KI21`, `KB23`, `KB24`, `KB27`) into `data/raw/`.
3. Run `python ml/src/data/build_paderborn.py` to generate anti-aliased 3200 Hz `train.npz`, `val.npz`, and `test.npz` in `data/processed/`.
