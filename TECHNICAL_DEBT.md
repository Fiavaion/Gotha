# Technical Debt Tracker

> Zero-tolerance project: this file should normally be near-empty. It exists to make any
> accepted deferral **visible and costed**, not to make debt routine. Core and foundation
> work is never deferred, because it costs several times more to fix later. New feature
> work halts while any critical item is open.

## Active debt

| ID | Item | Deferred | Est. cost to fix | Impact | Critical path? |
|----|------|----------|------------------|--------|----------------|
| TD-001 | The single-camera world levelling is not verified on real clips. Without it a camera tilted by 10° gives a character that leans by 10° and rises or sinks as the performer walks towards the camera. Built: the solve fits the floor to the planted balls of the feet (a RANSAC plane, then a least-squares refit) and levels the world when the contacts cover enough floor, recording the result under `levelling` in `solve/body.json`; verified on synthetic walks (10° pitch with 5° roll, 20° pitch, a held jump with 1 cm joint noise). First real clip (released weights, jumping on the spot): the fixed 60 × 30 cm span rule refused its floor, so the character leant 13°. The span rule is replaced by a per-direction one: the floor's height is fitted along and across the contacts' longest horizontal direction, each slope's error is the leave-one-stretch-out jackknife's (a planted stretch's frames share their errors, so frames are not counted as independent), and a direction is levelled only when its error is under 1.5°. On the jumping clip 72 of 83 floor contacts come from two stretches; side to side the slope is 0.9° ± 0.6° and is levelled, front to back it is −13.0° ± 2.0° and is refused, so the 13° lean remains and the record says why. Remaining: a check on a walking clip (it should pin both directions), and tune the contact speed, floor tolerance and the 1.5° limit if needed. | 2026-12-08, until the released SAM 3D Body weights are available: the random stand-in weights give no real foot contacts | Real clips to test on, and an hour or two to tune the thresholds | A take whose contacts are refused is not levelled, so a tilted camera still gives a leaning character; the README says when that happens | Yes: it must be verified before M0 is signed off on real clips |

## Deferral decision (fill in before accepting any deferral)

- **Item:** what is being deferred
- **Is it core, user-facing or a foundation others build on?** If yes, **do not defer.**
- **Features that will be built on top:** 0–1 is low risk · 2–5 must be documented · more than 5 is high risk
- **Cost now vs later:** hours now, against hours × (1 + 0.5 × milestones built on top) later
- **Justification and mitigation:** why, and how the risk is contained

## Resolved debt (evidence required, never "tests pass" alone)

| ID | Resolved | Evidence (fix + verified-working check + no TODO left) |
|----|----------|--------------------------------------------------------|
| TD-003 | 2026-12-09 | Fix: `tools/epic_baseline/ue_baseline.py` calls `IKRetargetBatchOperation.run_batch_retarget` with an `IKRetargetBatchOperationInputs` struct instead of the deprecated `duplicate_and_retarget`, with the same naming, target folder, no referenced assets and overwrite. Check: `tools/epic_baseline/run.py` on the 150-frame jumping clip in Unreal Engine 5.8.4 solved 150 of 150 frames, retargeted onto `metahuman_base_skel` and wrote the FBX; no call to the deprecated function is left. No TODO left. |
| TD-002 | 2026-12-09 | Fix: the checkpoint in `src/gotha/models/manifest.json` is pinned by its SHA-256 (`3b1cb897…6056`, size unchanged), read from Hugging Face by an account with access and confirmed by hashing the downloaded file. The LFS pointer pin kind is removed from the store, the licence check, the stand-in tool, the tests and ADR-0005. Check: the checkpoint already installed in the model store verified against the new pin with no download and no change to the file (same size and modification time); `tools/licence_check.py` exits 0. No TODO left. |

A debt item is resolved only with the fix, a verified-working check (seen running or
confirmed by the owner), and no TODO or FIXME left in the area. Green tests are not enough.
