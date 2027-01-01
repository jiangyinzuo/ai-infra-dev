"""Make container development code and shared SSH helpers importable in tests."""

import sys
from pathlib import Path

container_dev = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(container_dev), str(container_dev.parents[1])]
