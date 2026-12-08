# ADR-0003: Take folder format v1 and a normalised proxy video

**Date:** 2026-12-08
**Status:** Accepted
**Deciders:** Project owner

## Context

Each take is an open folder, so that any take can be re-solved later without recapture.
The folder layout is a file format: once takes exist on disk, changing it means writing a
migration.

Video from the target cameras cannot be read frame by frame in a naive way. Phones record
with rotation metadata, often at a variable frame rate, and iPhones record 10-bit HDR.
A decoder that ignores any of these gives sideways, washed-out or mistimed frames, and two
readers that handle them differently disagree about which frame is frame N.

## Decision

**Layout.** A take is a folder holding:

| Path | Content | Written from |
|---|---|---|
| `take.json` | Format version, name, creation time, frame rate, slate, one entry per camera | M0 |
| `video/<camera>.source.<ext>` | The imported file, byte for byte | M0 |
| `video/<camera>.mp4` | The proxy (below) | M0 |
| `keypoints2d/<camera>.npz` | 2D keypoints per frame, with a `.json` beside it naming the models used | M0 |
| `solve/` | The 3D solve, with the model versions and settings used | M0 |
| `export/` | Exported animation files | M0 |
| `sync.json`, `calibration.json` | Time offsets and camera calibration | M1 |

`take.json` carries `"format_version": 1`. A reader refuses a version it does not know.
Camera ids are `cam01`, `cam02` and so on. Paths inside `take.json` are relative to the
take folder, so a take can be moved or copied. The original file's own name is kept as a
plain string, without its folder.

**Proxy.** On import the app keeps the original file untouched and uses the system FFmpeg
to write a proxy beside it: upright (rotation applied), constant frame rate, 8-bit SDR
(HDR is tone-mapped to BT.709), H.264 in MP4 with a short keyframe interval. The take's
frame rate is the proxy's frame rate. Every later stage, including keypoints, the solve
and the interface, reads the proxy, so frame N means the same picture everywhere.

**Arrays.** Per-frame data is stored as NumPy `.npz`, one row per proxy frame. Image
coordinates are pixels in the proxy, origin at the top left.

**3D convention.** Inside the app, 3D data is right-handed with +Y up and +Z forward, in
centimetres, which is the convention of the MHR body model. Conversion to a target's
convention happens once, in the exporter for that target.

## Consequences

- ✅ One frame clock for every stage, whatever the camera.
- ✅ The original is preserved, so a better proxy or a re-solve never needs a recapture.
- ✅ Decoding the proxy needs nothing unusual, so a plain OpenCV reader is correct.
- ❌ Each take stores the video twice. Accepted: disk is cheaper than a wrong frame.
- ❌ Import takes as long as one FFmpeg encode.
- ❌ The proxy needs an H.264 encoder in the system FFmpeg. Import fails with a clear
  message if there is none.

## Alternatives considered

1. Decode the original everywhere with OpenCV — rejected. Rotation, variable frame rate
   and HDR handling differ by version and backend.
2. Decode the original through an FFmpeg pipe each time — rejected. It gives no fast
   random access for scrubbing, and a variable-rate file still has to be resampled the
   same way on every read.
3. One opaque project file — rejected by the open-folder decision.
