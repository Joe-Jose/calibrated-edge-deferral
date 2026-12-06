"""Create a rig session (plan §8.1): writes data/rig/<id>/session.json BEFORE any recording.

    python -m sentinel.rig.session --new --label dev --notes "first bring-up"

The label (dev | report) is required. `report` is refused unless sentinel/config/FREEZE_M4.json exists and its
sentinel_yaml_sha256 matches the current sentinel.yaml (plan §8.8).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from sentinel import config

ROOT = Path(__file__).resolve().parents[2]
DATA_RIG = ROOT / "data" / "rig"
LABELS = ("dev", "report")


class SessionError(RuntimeError):
    pass


def _git_describe() -> str:
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty", "--tags"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def check_freeze() -> None:
    if not config.FREEZE_JSON.exists():
        raise SessionError("label 'report' needs sentinel/config/FREEZE_M4.json (plan §8.8); none exists")
    want = json.loads(config.FREEZE_JSON.read_text(encoding="utf-8")).get("sentinel_yaml_sha256")
    if want != config.sha256():
        raise SessionError("sentinel.yaml does not match FREEZE_M4.json; report sessions refused")


def create(label: str, session_id: str | None = None, root: Path = DATA_RIG, **meta) -> Path:
    if label not in LABELS:
        raise SessionError(f"label must be one of {LABELS}")
    if label == "report":
        check_freeze()
    now = datetime.now(timezone.utc)
    sid = session_id or f"{now:%Y%m%d_%H%M%S}_{label}"
    d = Path(root) / sid
    if (d / "session.json").exists():
        raise SessionError(f"session {sid} already exists")
    d.mkdir(parents=True, exist_ok=True)
    doc = {"session_id": sid, "label": label, "created_utc": now.isoformat(timespec="seconds"),
           "bearings": meta.get("bearings", []), "fault": meta.get("fault", "none"),
           "schedule": meta.get("schedule", ""), "mount_id": meta.get("mount_id", ""),
           "fw": meta.get("fw", ""), "git": _git_describe(), "config_sha256": config.sha256(),
           "notes": meta.get("notes", "")}
    (d / "session.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return d


def load(session_id: str, root: Path = DATA_RIG) -> dict:
    p = Path(root) / session_id / "session.json"
    if not p.exists():
        raise SessionError(f"no session.json for '{session_id}': create it first (python -m sentinel.rig.session --new)")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("label") not in LABELS:
        raise SessionError(f"session '{session_id}' has no valid dev|report label")
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", action="store_true", required=True)
    ap.add_argument("--label", choices=LABELS, required=True)
    ap.add_argument("--id")
    ap.add_argument("--bearings", nargs="*", default=[])
    ap.add_argument("--fault", default="none")
    ap.add_argument("--schedule", default="")
    ap.add_argument("--mount-id", default="")
    ap.add_argument("--fw", default="")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    try:
        d = create(a.label, a.id, bearings=a.bearings, fault=a.fault, schedule=a.schedule, mount_id=a.mount_id,
                   fw=a.fw, notes=a.notes)
    except SessionError as e:
        raise SystemExit(f"refused: {e}")
    print(f"session {d.name} ({a.label}) -> {d / 'session.json'}")


if __name__ == "__main__":
    main()
