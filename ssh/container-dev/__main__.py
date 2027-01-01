#!/usr/bin/env python3
"""Entry point for the container development CLI."""

import sys
from pathlib import Path

if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    sys.path[:0] = [str(directory.parents[1]), str(directory)]
    from container_cli import main

    sys.exit(main())
