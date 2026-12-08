"""Command-line entry point."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from gotha import __version__
from gotha.errors import GothaError
from gotha.ingest import import_video
from gotha.take import Take


def _import(args: argparse.Namespace) -> None:
    folder = Path(args.take)
    take = Take.open(folder) if (folder / "take.json").exists() else Take.create(folder, args.name or folder.name)

    def show(fraction: float) -> None:
        print(f"\rimporting {fraction:4.0%}", end="", file=sys.stderr, flush=True)

    try:
        camera = import_video(take, args.video, progress=show)
    finally:
        print(file=sys.stderr)
    print(f"imported {camera.id}: {camera.width}x{camera.height}, {camera.frame_count} frames at {take.frame_rate} fps")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gotha")
    parser.add_argument("--version", action="version", version=f"gotha {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    import_parser = commands.add_parser("import", help="import a video into a take")
    import_parser.add_argument("video")
    import_parser.add_argument("--take", required=True, help="take folder, created if it has no take.json")
    import_parser.add_argument("--name", help="take name when creating (default: the folder name)")
    import_parser.set_defaults(run=_import)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except GothaError as error:
        print(f"error [{error.code}]: {error.message}", file=sys.stderr)
        return 1
    return 0
