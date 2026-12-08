# ADR-0002: The app's own code is licensed under Apache 2.0

**Date:** 2026-12-08
**Status:** Accepted
**Deciders:** Project owner

## Context

The requirements left the licence for the app's own code open between MIT, Apache 2.0 and
GPL. The repository is public, so it needs a licence before anyone can use or contribute
to it. The choice is hard to reverse once outside contributions arrive, because every
contributor would have to agree to a change.

Three facts constrain it:

- The project includes a C++ plugin that links against Unreal Engine. Epic's licence does
  not allow engine code to be combined with code under GPL-style copyleft terms.
- The components the app is built on (the MHR body model, the RTMDet and RTMW keypoint
  models, PyTorch, ONNX Runtime, OpenCV) are under Apache 2.0 or BSD-style licences.
  PySide6 is LGPL and is used as an unmodified library.
- The app is free, but its users make commercial work with it, and a binding decision
  already excludes AGPL and non-commercial components.

## Decision

All code and documentation in this repository are licensed under the **Apache License,
Version 2.0**. The full text is in `LICENSE`.

- `pyproject.toml` declares `license = "Apache-2.0"`.
- Model weights are not part of the repository and keep their own licences. They are
  downloaded on first run behind a licence screen.
- Each release ships a third-party notices file listing the licences of its dependencies.

## Consequences

- ✅ One permissive licence covers the Python app, the solver package and the Unreal
  plugin, so nothing has to be split by licence.
- ✅ An explicit patent grant, which MIT lacks.
- ✅ The same licence as the body model and keypoint models, so borrowing from and
  contributing to those projects is straightforward.
- ❌ Others may build closed products on this code. Accepted: the aim is wide use.
- ❌ GPL-licensed libraries cannot be linked into the default build. This matches the
  existing rule that keeps AGPL and non-commercial components out.

## Alternatives considered

1. MIT — rejected. It is as permissive but has no patent grant, and it differs from the
   licence of the main components for no benefit.
2. GPL — rejected. It cannot cover the Unreal plugin, and it would restrict how users
   combine the solver package with their own tools.
