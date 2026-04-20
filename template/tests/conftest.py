"""Pytest config: ensure template/ is on sys.path so `from src...` works
both when the template sits at the repo root and when it's still
nested under `template/`."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
