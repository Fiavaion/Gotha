# Technical Debt Tracker

> Zero-tolerance project: this file should normally be near-empty. It exists to make any
> accepted deferral **visible and costed**, not to make debt routine. Core and foundation
> work is never deferred, because it costs several times more to fix later. New feature
> work halts while any critical item is open.

## Active debt

| ID | Item | Deferred | Est. cost to fix | Impact | Critical path? |
|----|------|----------|------------------|--------|----------------|
| TD-001 | The single-camera world is not levelled. The solve takes the camera's up as the world's up, so a camera tilted by 10° gives a character that leans by 10° and rises or sinks as the performer walks towards the camera. Fix: fit the floor from the foot contacts and level the world, or take the floor from calibration when the Align stage exists. | 2026-12-08, until the released SAM 3D Body weights are available: the fit cannot be tested on the random stand-in weights | 1 slice (about a day), plus real clips to test on | Wrong lean and height drift on any clip filmed with a tilted camera. The README tells users to keep the camera level | Yes: it must be fixed before M0 is signed off on real clips |
| TD-002 | The gated SAM 3D Body checkpoint is pinned by the git id of its Git LFS pointer (a SHA-1 over the SHA-256 and size), because Hugging Face hides the SHA-256 without access (ADR-0005). Fix: pin the SHA-256 directly and remove the pointer pin kind. | 2026-12-08, until an account with access can read the hash | Under an hour | A weaker pin than the other models have; no practical attack is known | No |
| TD-003 | `tools/epic_baseline/ue_baseline.py` calls `duplicate_and_retarget`, which Unreal Engine 5.8 marks as deprecated. | 2026-12-08 | An hour when the replacement call is needed | The baseline tool may stop working on a later engine version. The app itself is not affected | No |

## Deferral decision (fill in before accepting any deferral)

- **Item:** what is being deferred
- **Is it core, user-facing or a foundation others build on?** If yes, **do not defer.**
- **Features that will be built on top:** 0–1 is low risk · 2–5 must be documented · more than 5 is high risk
- **Cost now vs later:** hours now, against hours × (1 + 0.5 × milestones built on top) later
- **Justification and mitigation:** why, and how the risk is contained

## Resolved debt (evidence required, never "tests pass" alone)

| ID | Resolved | Evidence (fix + verified-working check + no TODO left) |
|----|----------|--------------------------------------------------------|
| | | |

A debt item is resolved only with the fix, a verified-working check (seen running or
confirmed by the owner), and no TODO or FIXME left in the area. Green tests are not enough.
