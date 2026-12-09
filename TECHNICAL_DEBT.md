# Technical Debt Tracker

> Zero-tolerance project: this file should normally be near-empty. It exists to make any
> accepted deferral **visible and costed**, not to make debt routine. Core and foundation
> work is never deferred, because it costs several times more to fix later. New feature
> work halts while any critical item is open.

## Active debt

| ID | Item | Deferred | Est. cost to fix | Impact | Critical path? |
|----|------|----------|------------------|--------|----------------|
| TD-001 | The single-camera world levelling is not verified on real clips. Without it a camera tilted by 10° gives a character that leans by 10° and rises or sinks as the performer walks towards the camera. Built: the solve fits the floor to the planted balls of the feet (a RANSAC plane, then a least-squares refit) and levels the world when the contacts cover enough floor, recording the result under `levelling` in `solve/body.json`; verified on synthetic walks (10° pitch with 5° roll, 20° pitch, a held jump with 1 cm joint noise). Remaining: run it on real clips with the released SAM 3D Body weights, check the contact speed and floor tolerance against real monocular depth noise, and tune them if needed. | 2026-12-08, until the released SAM 3D Body weights are available: the random stand-in weights give no real foot contacts | Real clips to test on, and an hour or two to tune the thresholds | A take whose contacts are refused is not levelled, so a tilted camera still gives a leaning character; the README says when that happens | Yes: it must be verified before M0 is signed off on real clips |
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
