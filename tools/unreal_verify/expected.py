"""Writes what a take's FBX export should show in Unreal: key count, length, and per exported
frame the direction of every retargeted segment in Unreal mesh space, taken from the take's
own solve (`solve/body.npz`) at the same instants.

Usage: uv run python tools/unreal_verify/expected.py <take folder> <out.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from gotha import mhr
from gotha.export.animation import BODY_FILE, load_body, resample_times, unreal_frame_rate
from gotha.retarget import METAHUMAN
from gotha.take import Take


def expected(folder: Path) -> dict:
    take = Take.open(folder)
    _, positions, _, _ = load_body(take.solve_dir / BODY_FILE)
    rate = unreal_frame_rate(take.frame_rate)
    frames = len(positions)
    times = resample_times(frames, take.frame_rate, rate) if rate != take.frame_rate else np.arange(frames, dtype=float)
    low = np.floor(times).astype(int)
    high = np.minimum(low + 1, frames - 1)
    weight = (times - low)[:, None, None]
    sampled = ((1 - weight) * positions[low] + weight * positions[high]) @ np.array(METAHUMAN.world_from_source).T
    segments = METAHUMAN.segments()
    index = mhr.skeleton().index
    directions = {}
    for name, (_, (start, end)) in segments.items():
        vectors = sampled[:, index(end)] - sampled[:, index(start)]
        directions[name] = (vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)).tolist()
    return {
        "fps": float(rate),
        "keys": len(times),
        "length": (len(times) - 1) / float(rate),
        "segments": {name: list(bones) for name, (bones, _) in segments.items()},
        "directions": [{name: directions[name][k] for name in segments} for k in range(len(times))],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("take", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    args.out.write_text(json.dumps(expected(args.take)), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
