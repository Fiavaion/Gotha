"""Command-line entry point."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from gotha import __version__
from gotha.errors import GothaError
from gotha.ingest import import_video
from gotha.keypoints import detect_keypoints
from gotha.models import ModelStore
from gotha.take import Take


def _import(args: argparse.Namespace) -> None:
    folder = Path(args.take)
    take = Take.open(folder) if (folder / "take.json").exists() else Take.create(folder, args.name or folder.name)

    try:
        camera = import_video(take, args.video, progress=_show_progress("importing"))
    finally:
        print(file=sys.stderr)
    print(f"imported {camera.id}: {camera.width}x{camera.height}, {camera.frame_count} frames at {take.frame_rate} fps")


def _show_progress(label: str):
    def show(fraction: float) -> None:
        print(f"\r{label} {fraction:4.0%}", end="", file=sys.stderr, flush=True)

    return show


def _models_list(args: argparse.Namespace) -> None:
    store = ModelStore()
    for model in store.manifest.values():
        print(f"{model.id}  {model.licence}  {'installed' if store.is_installed(model.id) else 'not installed'}")


def _models_fetch(args: argparse.Namespace) -> None:
    store = ModelStore()
    models = [store.model(model_id) for model_id in args.models]
    if not args.accept_licence:
        pending = [m for m in models if not store.licence_accepted(m.id)]
        if pending:
            lines = [f"{m.id}: {m.licence} ({m.licence_url})" for m in pending]
            raise GothaError("licence_not_accepted", "Read these licences, then repeat with --accept-licence:\n" + "\n".join(lines))
    for model in models:
        if not store.licence_accepted(model.id):
            store.accept_licence(model.id)
        try:
            store.fetch(model.id, progress=_show_progress(f"fetching {model.id}"))
        finally:
            print(file=sys.stderr)
        print(f"{model.id}: installed")


def _keypoints(args: argparse.Namespace) -> None:
    try:
        detect_keypoints(Take.open(args.take), ModelStore(), args.camera, progress=_show_progress("keypoints"))
    finally:
        print(file=sys.stderr)
    print(f"wrote {Path(args.take) / 'keypoints2d' / args.camera}.npz")


def _gui(args: argparse.Namespace) -> int:
    from gotha.ui.app import main as run_gui  # imported here so the command line works without PySide6

    return run_gui()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gotha")
    parser.add_argument("--version", action="version", version=f"gotha {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    import_parser = commands.add_parser("import", help="import a video into a take")
    import_parser.add_argument("video")
    import_parser.add_argument("--take", required=True, help="take folder, created if it has no take.json")
    import_parser.add_argument("--name", help="take name when creating (default: the folder name)")
    import_parser.set_defaults(run=_import)
    models_parser = commands.add_parser("models", help="list and fetch model weights")
    models_commands = models_parser.add_subparsers(dest="models_command", required=True)
    models_commands.add_parser("list", help="list the models and whether they are installed").set_defaults(run=_models_list)
    fetch_parser = models_commands.add_parser("fetch", help="download models")
    fetch_parser.add_argument("models", nargs="+", metavar="model")
    fetch_parser.add_argument("--accept-licence", action="store_true", help="accept the licence of every model named")
    fetch_parser.set_defaults(run=_models_fetch)
    keypoints_parser = commands.add_parser("keypoints", help="detect 2D keypoints in a take")
    keypoints_parser.add_argument("take")
    keypoints_parser.add_argument("--camera", default="cam01")
    keypoints_parser.set_defaults(run=_keypoints)
    commands.add_parser("gui", help="open the graphical interface").set_defaults(run=_gui)
    args = parser.parse_args(argv)
    try:
        status = args.run(args)
    except GothaError as error:
        print(f"error [{error.code}]: {error.message}", file=sys.stderr)
        return 1
    return status or 0
