"""Command line entry: python run.py briefs/runa.md"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="run.py", description="Turn a Brief into a short-form ad video plus traces.json.")
    parser.add_argument("brief", help="path to the Brief markdown file, for example briefs/runa.md")
    parser.add_argument("--seed", type=int, default=None,
                        help="optional Run_Seed. Without it the Harness draws a fresh seed from system entropy.")
    parser.add_argument("--outputs", default=None, help="output directory (default: outputs/)")
    args = parser.parse_args(argv)

    from .pipeline import Pipeline  # imported late so --help stays fast

    pipeline = Pipeline(args.brief, seed=args.seed, outputs_dir=Path(args.outputs) if args.outputs else None)
    code = pipeline.run()
    sys.stdout.flush()
    sys.stderr.flush()
    # Daemon worker threads may still be blocked on a network call; leave without waiting for them.
    os._exit(code)


if __name__ == "__main__":  # pragma: no cover
    main()
