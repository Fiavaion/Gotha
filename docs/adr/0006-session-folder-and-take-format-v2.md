# ADR-0006: Session folder and take format v2 for several cameras

**Date:** 2026-12-10
**Status:** Accepted 2026-12-10. Built in M1, after M0 is signed off.
**Deciders:** Project owner

## Context

M1 records and imports several cameras per take, synchronises them and calibrates them.
Take format v1 (ADR-0003) has one frame rate per take and reserves `sync.json` and
`calibration.json` without defining them.

Cameras in one take run at different rates: a Canon 250D at 50 fps, phones at 30 or
60 fps. Resampling every camera to one rate would invent or drop frames, and the
triangulation in M2 would treat invented frames as real views.

The PRD requires calibration and sync to be saved once and reused by every take in a
session. The binding take-folder decision requires every take to stay self-contained, so
it can be re-solved without the session around it.

## Decision

**Session folder.** A session is a folder holding `session.json` (format version, name,
created, camera list with device names and lens notes, and for each camera the app
records itself its latency in seconds, measured once per session), `calibration.json` (the session's
calibration, once made), `calibration/` (the board recordings it was made from) and
`takes/<take>/`.

**Take format v2.** `take.json` carries `"format_version": 2`. The take-level
`frame_rate` moves into each camera entry, as the proxy's own rate. Everything else in
ADR-0003 stands: one proxy per camera, constant rate per camera, frame N of a camera means
the same picture everywhere.

**Calibration is copied, not referenced.** When a take uses the session's calibration,
the file is copied into the take as `calibration.json`, with the SHA-256 of the session
file it came from. The session's file is written once; every take holds an identical
copy, so a take moved out of its session still re-solves.

**`calibration.json`.** Format version; board definition (squares, marker size in mm,
ArUco dictionary); per camera: image size, camera matrix, distortion coefficients
(OpenCV's rational model), rotation (Rodrigues vector) and translation in centimetres from
world to camera, and the mean reprojection error in pixels with the number of board views
used. World frame: ADR-0003's convention (+Y up, +Z forward, centimetres), origin and
facing set from the board on the floor.

**`sync.json`.** Format version; the reference camera; per camera: `offset_seconds` (add
to that camera's frame time to get reference time), the method (`audio`, `flash`,
`motion`, `manual`, or `recorded` for cameras the app recorded on one clock), a
confidence, and any manual nudge kept apart from the measured offset so it can be undone.
Frame time of frame N of a camera is N divided by its own rate. Files recorded on the
camera (SD cards, phone takes) are synced per take, since each starts at its own moment;
cameras the app records take their offset from the session's measured latency.

**Migration.** A v1 take opens as v2 with its single camera carrying the take's rate,
and is written back as v2 on the next save. A reader still refuses any version it does
not know.

## Consequences

- ✅ No invented frames: each camera's frames stay as recorded; M2 interpolates 2D
  keypoints onto the reference clock.
- ✅ Takes stay self-contained, as the binding decision requires.
- ✅ One calibration per session, with a hash that shows which takes share it.
- ❌ Every stage that read `take.frame_rate` now reads a camera's rate. The M0 code paths
  change in the same slice; no v1 path is kept beside v2.
- ❌ A recalibrated session leaves older takes on the old calibration until they are
  updated on purpose. Accepted: changing a solved take's calibration silently would be
  worse.

## Alternatives considered

1. Resample every proxy to one session rate — rejected: invents frames.
2. Takes reference the session's calibration by path — rejected: a moved take loses it,
   against the binding take-folder decision.
3. Store offsets in frames rather than seconds — rejected: frames of different rates do
   not add up.
