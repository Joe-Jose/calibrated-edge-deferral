"""Bench calibration files shared by calibrate / record / viewer.

data/rig/cal_acs712.json (gitignored with data/rig/) holds the motor-off ACS712 zero measured by
`python -m sentinel.calibrate`. The recorder copies the one it used into each session directory.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from sentinel.rig.session import DATA_RIG

CAL_ACS712 = DATA_RIG / "cal_acs712.json"
SCHEMA = "sentinel.cal.acs712/1"


def load_acs712(path: str | Path | None = CAL_ACS712) -> dict | None:
    if path is None or not Path(path).exists():
        return None
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return doc if doc.get("schema") == SCHEMA else None


def save_acs712(doc: dict, path: str | Path = CAL_ACS712) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"schema": SCHEMA, **doc}, indent=2), encoding="utf-8")
    return p


def zero_mv(cal: dict | None) -> float | None:
    """Sensor-side zero (mV) for dsp.vtach.mv_to_amps, or None (nominal VCC/2 from sentinel.yaml)."""
    return None if cal is None else float(cal["zero_sensor_mv"])


def describe(cal: dict | None) -> str:
    if cal is None:
        return "ACS712 zero: nominal (no cal_acs712.json; run python -m sentinel.calibrate)"
    age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(cal["created_utc"])).total_seconds() / 3600
    return (f"ACS712 zero: {cal['zero_pin_mv']:.1f} mV at pin = {cal['zero_sensor_mv']:.1f} mV sensor "
            f"(calibrated {age_h:.1f} h ago, boot {cal.get('boot_id')})")
