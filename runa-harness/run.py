#!/usr/bin/env python3
"""One command: python run.py briefs/<brief>.md  ->  outputs/<brief>/final.mp4 and outputs/<brief>/traces.json"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
