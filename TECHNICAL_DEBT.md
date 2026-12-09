# Technical Debt Tracker

> Zero-tolerance project: this file should normally be near-empty. It exists to make any
> accepted deferral **visible and costed**, not to make debt routine. Core and foundation
> work is never deferred, because it costs several times more to fix later. New feature
> work halts while any critical item is open.

## Active debt

| ID | Item | Deferred | Est. cost to fix | Impact | Critical path? |
|----|------|----------|------------------|--------|----------------|
| TD-001 | The single-camera world levelling is not verified on real clips. Without it a camera tilted by 10° gives a character that leans by 10° and rises or sinks as the performer walks towards the camera. Built: the solve fits the floor to the planted balls of the feet (a RANSAC plane, then a least-squares refit) and levels the world when the contacts cover enough floor, recording the result under `levelling` in `solve/body.json`; verified on synthetic walks (10° pitch with 5° roll, 20° pitch, a held jump with 1 cm joint noise). First real clip (released weights, jumping on the spot): 83 contacts fit a floor tilted 13.7°, and the standing performer leans 12.9° the same way, so the fit agrees with posture to within 1°; but the contacts span 88 cm by 19 cm, under the 30 cm minimum, so the take was not levelled and the character leans 13°. The fixed span minimums are too strict. Remaining: a less strict acceptance rule (proposed: a limit on the fitted floor's uncertainty instead of fixed spans), a check on a walking clip, and tune the contact speed and floor tolerance if needed. | 2026-12-08, until the released SAM 3D Body weights are available: the random stand-in weights give no real foot contacts | Real clips to test on, and an hour or two to tune the thresholds | A take whose contacts are refused is not levelled, so a tilted camera still gives a leaning character; the README says when that happens | Yes: it must be verified before M0 is signed off on real clips |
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
| TD-002 | 2026-12-09 | Fix: the checkpoint in `src/gotha/models/manifest.json` is pinned by its SHA-256 (`3b1cb897…6056`, size unchanged), read from Hugging Face by an account with access and confirmed by hashing the downloaded file. The LFS pointer pin kind is removed from the store, the licence check, the stand-in tool, the tests and ADR-0005. Check: the checkpoint already installed in the model store verified against the new pin with no download and no change to the file (same size and modification time); `tools/licence_check.py` exits 0. No TODO left. |

A debt item is resolved only with the fix, a verified-working check (seen running or
confirmed by the owner), and no TODO or FIXME left in the area. Green tests are not enough.
