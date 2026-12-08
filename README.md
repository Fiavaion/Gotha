# Gotha

Gotha is a free, open-source Windows app that turns ordinary video into body and hand
animation for MetaHuman characters in Unreal Engine 5.8 or later. It needs no suit and no
markers: a DSLR, a phone or a webcam is the capture device.

> **Status: early development.** Nothing here is usable yet. The first milestone is being
> built: one video clip in, an FBX animation that plays on a stock MetaHuman out.

## What it will do

- **One camera or several.** Solve from 1 to 8 static cameras. More cameras handle
  turning, floor work and crossed limbs that one view cannot resolve.
- **Offline and live.** High-quality offline solves first, then live body streaming into
  Unreal through Live Link.
- **Mixed consumer cameras.** DSLRs, iPhones, Android phones, webcams and HDMI capture
  cards, with guided synchronisation and calibration.
- **Local only.** All processing runs on your PC or on a solve server on your own network.
  No account, no cloud and no telemetry.
- **Open formats.** FBX for Unreal, plus BVH, USD and glTF for Blender, Maya and Unity.
- **English and Irish.** The interface switches between the two while running.

Face animation is left to Epic's MetaHuman solvers. Gotha supplies the video they need.

Version 1 captures one performer with static cameras.

## How it works

1. Video is imported or recorded, then aligned in time and space.
2. Whole-body 2D keypoints are found in every view (RTMDet and RTMW).
3. The body is solved onto the MHR body model: from one view with SAM 3D Body, or from
   several views by triangulation and a model fit.
4. The result is retargeted to the MetaHuman body skeleton and exported, so it plays on
   any MetaHuman with no retargeting in the engine.

## Requirements

| | |
|---|---|
| Operating system | Windows 11 |
| Graphics card | NVIDIA. 12 GB VRAM recommended, 8 GB minimum |
| Memory | 32 GB RAM |
| Unreal Engine | 5.8 or later |
| Video tools | FFmpeg installed on the system |

## Development

The project is managed with [uv](https://docs.astral.sh/uv/) and needs Python 3.11 or
later.

```
uv sync
uv run pytest
```

Design decisions are recorded in [docs/adr/](docs/adr/).

## Licence

Gotha's code is licensed under the [Apache License 2.0](LICENSE).

Model weights are not part of this repository. They are downloaded on first run, and each
keeps its own licence, which the app shows before the download starts. No SMPL-family,
AGPL or non-commercial component is used.
