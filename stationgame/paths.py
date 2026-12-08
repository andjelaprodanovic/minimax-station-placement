"""Output folders (override the root with the environment variable STATIONGAME_OUT)."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("STATIONGAME_OUT", Path(__file__).resolve().parent.parent))


def out(sub, name):
    d = ROOT / sub
    d.mkdir(parents=True, exist_ok=True)
    return d / name
