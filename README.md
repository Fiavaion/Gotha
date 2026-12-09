# Gotha

Gotha is a free, open-source Windows app that turns ordinary video into body and hand
animation for MetaHuman characters in Unreal Engine 5.8 or later. It needs no suit and no
markers: a DSLR, a phone or a webcam is the capture device.

> **Status: early development.** The first milestone is built and under test: one video
> clip in, an FBX animation that plays on a stock MetaHuman out. It runs from source only,
> there is no installer yet, and it has not been tested on a range of cameras and graphics
> cards. Everything under "What it will do" beyond that single-camera path is still to come.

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

### Trying the single-camera path

```
uv run gotha gui
```

**File > Import video** takes a clip of one performer, filmed with a camera that does not
move. Gotha finds the keypoints, solves the body and writes `export/<take>.fbx` in the take
folder. Import that file in Unreal Engine onto the MetaHuman body skeleton
(`metahuman_base_skel`), with "Import only animations" on and the first frame used as the
reference pose.

The same steps from the command line, where the models are fetched by name (`gotha models
list` shows them) and `--accept-licence` records that you have read each licence:

```
uv run gotha models fetch <model> [<model> ...] --accept-licence
uv run gotha import <video> --take <take folder>
uv run gotha keypoints <take folder>
uv run gotha solve <take folder>
uv run gotha export <take folder>
```

Things to know first:

- The models download on first use, after a screen that shows each licence. The SAM 3D
  Body weights are gated on Hugging Face: request access to `facebook/sam-3d-body-vith`
  with your own account, then sign in with the Hugging Face command line or paste a token
  into the licence screen.
- The first export reads the MetaHuman skeleton from your own Unreal Engine 5.8 install,
  which takes about half a minute. Set `GOTHA_UNREAL` if the engine is not where the Epic
  launcher put it.
- With one camera, Gotha finds the floor from where the feet stand still and levels the
  world to it, so a tilted camera does not give a leaning character. It levels each
  direction, along the performer's main line of travel and across it, only when the
  planted feet pin the floor's slope in that direction to within 1.5°. Standing in one
  spot, or a few steps on the spot, leaves that direction as the camera saw it, so it
  still needs a level camera; `solve/body.json` records under `levelling` which
  directions were levelled, by how much, and if not, why.
- `tools/epic_baseline/run.py` solves the same clip with Epic's own markerless body
  tracker, for comparison.

## Licence

Gotha's code is licensed under the [Apache License 2.0](LICENSE).

Model weights are not part of this repository. They are downloaded on first run, and each
keeps its own licence, which the app shows before the download starts. No SMPL-family,
AGPL or non-commercial component is used.
