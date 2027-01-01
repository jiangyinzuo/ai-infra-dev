#!/usr/bin/env python3
"""Entry point for the unified ai-infra-dev CLI (Python 3.9+ for host commands)."""

import sys
from pathlib import Path

if __name__ == "__main__":
    root = str(Path(__file__).resolve().parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from ai_infra_dev.cli import main

    sys.exit(main())
