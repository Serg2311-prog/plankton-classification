"""Entry point for the sequential study.

The comparisons are not independent grid cells: each block uses the choice
from the previous one. Use this script the same way as scripts/run_all.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_all import main

if __name__ == "__main__":
    raise SystemExit(main())
