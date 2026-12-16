"""Launch the local Guitar Chord & Fretboard Preview Web UI."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from guitar_ml.live.server import create_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Start the guitar-ml Live Chord Preview UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    app = create_app(project_root)
    print(f"guitar-ml Live Chord Preview UI -> http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
