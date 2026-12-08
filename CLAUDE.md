# Rule #0 — This file is the source of truth

Read this file first, every session. Order of authority, highest first: (1) this file,
(2) the user's direct instructions, (3) other docs, (4) config files, (5) conversation
summaries. The higher one wins any conflict. If the user says you are wrong, re-read this
file before arguing. If you are unsure, ask. Do not guess.

Personal and machine-specific guidance lives in an untracked `CLAUDE.local.md`.

# Success Metric

- **Final gate:** every acceptance criterion of milestones M0 to M6 is met, and a new user
  gets from a phone clip to a moving MetaHuman using the written guide alone.
- **Current gate: M0.** One clip goes in, the single-camera solve runs, and the exported
  FBX plays on a stock MetaHuman in Unreal Engine 5.8 with no retargeting in the engine.
- Milestones are sequential gates. Nothing is built on a milestone until its gate has been
  seen working. Feature count and test coverage are not the measure.

M0 acceptance criteria:

1. A 60-second 1080p clip from a Canon 250D, an iPhone and an Android phone each imports
   and solves with no manual steps.
2. The exported FBX plays on a stock MetaHuman in Unreal 5.8 with no retargeting in the
   engine.
3. The single-camera solve completes on an 8 GB GPU. Solve time and peak VRAM are recorded
   for 8 GB and 12 GB cards.
4. The same clips are processed with Epic's Markerless Motion Capture plugin and kept as
   the baseline.
5. A CI licence check confirms no SMPL-family, AGPL or non-commercial component.
6. The interface switches between English and Irish at runtime.

# Project Overview

Gotha is a free, open-source Windows 11 desktop app that turns video from DSLRs, phones
and webcams into body and hand animation for MetaHuman characters in Unreal Engine 5.8 or
later. It works from 1 to 8 static cameras, offline at high quality and live over Live
Link. Face animation is delegated to Epic's solvers. Version 1 captures one performer.

**Stack:** Python 3.11+, PySide6, PyTorch, ONNX Runtime with optional TensorRT, OpenCV and
a shared FFmpeg install. The Unreal Live Link source plugin is C++.

**Components**

| Component | Responsibility | Runs on |
|---|---|---|
| Capture and ingest | Preview, record and import video | Windows app |
| Align | Time offset per camera, calibration, floor and origin | Windows app |
| Solver package | Keypoints, triangulation, MHR fit, hands, temporal clean-up. One Python package with a command-line entry point | App process or solve server |
| Retarget and export | MHR to the MetaHuman skeleton and a generic skeleton. FBX, BVH, USD and glTF | App process or solve server |
| Real-time loop | Low-latency solver variant with a UDP sender | Windows app |
| Live Link source plugin | Receives UDP and publishes an Animation-role subject | Unreal Editor |
| Solve server | Job queue reachable over the LAN | Linux, x86-64 or ARM64 |

**Milestone order:** M0 foundations (one camera, offline, FBX out) → M1 record many
cameras → M2 multi-camera solve → M3 clean-up and export (Gate A) → M4 live body →
M5 live face and sync (Gate B) → M6 solve server, installer, docs and release.

## Binding decisions

These are fixed. Changing one needs the owner's approval and an ADR.

- **Licensing:** MHR is the internal body model. No SMPL-family code or weights, and no
  AGPL or non-commercial dependency, enters the repository, the default build or the
  installer. Research models may only be user-installed extensions.
  The app's own code is Apache 2.0 (ADR-0002).
- **Models:** RTMDet and RTMW for keypoints, SAM 3D Body for mesh recovery. Weights
  download on first run behind a licence screen. They are never committed.
- **Privacy:** no cloud calls and no telemetry. The only network use is LAN streams and
  the first-run model download.
- **Portability:** the solver core has no Windows-only or x86-only dependency. It must
  also run on a Linux ARM64 solve server.
- **Solving location:** in-process on the PC, or on a LAN solve server using the same
  solver package. Never on the camera or phone.
- **Unreal plugin:** thin. It receives the app's versioned UDP protocol and copies values.
  It does no solving and no unit or axis conversion.
- **Retargeting:** the app retargets to the MetaHuman body skeleton before output.
- **Take folder:** each take is an open folder (`take.json`, `video/`,
  `calibration.json`, `sync.json`, `keypoints2d/`, `solve/`, `export/`), so any take can
  be re-solved without recapture.
- **Languages:** all interface text is externalised from M0. English is the default and
  Irish is switchable at runtime. No hard-coded user-facing strings.
- **Hardware floor:** the minimum specification is 12 GB VRAM and 32 GB RAM. The app must
  still run on 8 GB VRAM.
- **Order:** offline multi-camera is built before real time. All milestones are in scope
  and run in order.

# Build & Test

- Install: `uv sync`
- Test: `uv run pytest`
- Build, lint and typecheck: not set up. Each is added when the code that needs it exists.

# Testing

- Runner: pytest. Run everything with `uv run pytest`. Scope a run with a path or `-k`,
  for example `uv run pytest tests/test_take.py -k import`.
- Depth: one smoke test that walks the current gate's path end to end, plus unit tests for
  the core modules. Coverage percentage is not a goal.
- The smoke test is the release gate. Tests are written with the code they cover, starting
  with M0's first slice. There are no placeholder tests.
- While editing, run only the tests for the code you touched. Run the whole suite once at
  the end of a milestone slice.

# Workflow Conventions

- `main` is the release branch and stays working. Do each slice on a short-lived branch.
- One feature or fix per commit. No `wip` commits on `main`.
- Throwaway output goes in `.scratch/` (ignored), not beside the source.

# Coding Guidelines

- Think before coding, keep it simple, make surgical changes, and tie "done" to a check
  that can be run.
- **Minimalism ladder, in order:** does this need to exist? Does the standard library do
  it? A platform feature? A dependency already installed? Can it be one line? Only then
  write the minimum that works. Never cut validation, error handling, security or
  accessibility to be minimal.
- **Reviewer pass:** after writing code, re-read the diff as a reviewer who intends to
  reject it (bugs, over-engineering, scope creep, missing tests). Fix what you find before
  calling it done. Risky changes get a second reviewer with fresh context.
- Solver code must stay importable without PySide6, so the solve server can run headless.

# Zero Technical Debt (non-negotiable)

- Delete old code. Do not comment it out. No dead code, no "just in case" branches and no
  parallel code paths. Git is the backup.
- Fix debt when it appears. "DEFERRED", "TODO Phase X", "TEMPORARY" or "refactor later" in
  a core path means stop and fix it.
- Core and foundation work is never deferred. Any accepted deferral of a non-critical item
  is logged and costed in `TECHNICAL_DEBT.md`.
- A refactor removes the old path in the same change.
- If a deadline would require taking on debt, say so and get a decision.

# Done means verified working

- A feature is done when its real behaviour has been seen working, not when tests are
  green. For the app, launch it and operate it. For an export, open it in the target tool.
- Write checkable acceptance criteria before building anything non-trivial ("the FBX
  imports with 0 warnings and the root bone is named `root`", not "looks right").
- Do not build on a foundation that has not been verified.
- Before reporting progress, check each claim against something that was actually run. If
  it was not verified, say so.

# Scope & Dependencies

- Version 1 non-goals are binding: several performers in one take, moving or handheld
  cameras, a face solver of our own, processing on the phone or camera, companion capture
  apps, cloud processing, accounts or telemetry, a macOS build, prop tracking, and claims
  of biomechanical accuracy.
- Add a dependency only when the current milestone needs it. Check its licence against
  the licensing decision first.
- Validate each interface with dummy data before building the pipeline behind it.

# Change Boundaries

- **Never without the owner's explicit approval:**
  - changing a binding decision above;
  - adding a dependency or model that is SMPL-family, AGPL or non-commercial;
  - committing model weights or footage;
  - pushing, tagging or publishing a release;
  - adding or changing CI (`.github/`).
- **Surgical scope:** a change touches only what the task needs. Do not edit shared code
  unless a failing test proves it is necessary.
- Never commit secrets or credentials. They live in the environment or the OS keychain.

# Architecture Decision Records

- Every hard-to-reverse decision (library, file format, protocol, architecture change)
  gets a short ADR in `docs/adr/`, written before implementation.
- A decision that depends on a measurement is marked "Proposed — pending spike" until the
  spike has run. M0 has two: whether SAM 3D Body fits in 8 GB VRAM, and whether the MHR to
  MetaHuman retarget holds without clean-up in the engine.

# Dev & Bug-Fix Discipline

- Build, test, commit, one change at a time: explore, plan, implement, reviewer pass,
  verify working, commit.
- **Bugs:** reproduce first. Add logging or a visual check before reading a lot of code.
  If the cause is not found in about five minutes, change approach. Test the fix, then
  remove the diagnostic code.
- **"Completely broken" usually has several causes.** Check the whole chain (video →
  keypoints → solve → retarget → export) and compare expected with actual at each step.
- **Test the user's workflow, not only the classes.** The smoke test along the Success
  Metric path matters more than coverage.
