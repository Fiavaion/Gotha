# ADR-0005: How SAM 3D Body is obtained and run

**Date:** 2026-12-08
**Status:** Accepted. The memory figures were measured with the released weights on
2026-12-09 (below), with solve time on the idle 16 GB development card; real 8 GB and
12 GB cards are still to be measured.
**Deciders:** Project owner

## Context

The single-camera solve runs SAM 3D Body on each frame. Its code and its weights are both
under the SAM License, a custom licence that permits commercial use and redistribution
with conditions. The code is a public repository that is not packaged for installation.
The weights are in a gated repository: a person must request access with their own
account and wait for approval.

The app must run on an 8 GB graphics card, must make no network call other than the
first-run model download, and must keep custom-licensed material out of this repository.

A spike built the published ViT-H architecture from the public code with randomly
initialised weights, because memory use does not depend on the values of the weights.
At batch size 1 on 1080p frames, with body and hands:

| Precision | Peak reserved | Completed under a 7.0 GB cap |
|---|---|---|
| Full (fp32) | 4.5 GB | Yes |
| Half-precision backbone (fp16) | 3.2 GB | Yes |

The rule fixed beforehand was 6.5 GB or less. Some decoder settings had to be assumed,
because the release configuration is in the gated repository. With a deliberately
oversized decoder the peak was still 4.6 GB at fp16. In 14 measured runs with network
access blocked, the inference path made no network attempt.

Measured with the released ViT-H checkpoint on a 16 GB card, capped to emulate smaller
ones, solving a 150-frame 1080p clip with body and hands at the release configuration's
precision (bf16):

| Cap | PyTorch peak reserved | Whole-card peak, other programs included | Completed |
|---|---|---|---|
| 7.0 GB (8 GB card) | 3.15 GiB | 4.43 GiB (1.21 GiB in use before the solve) | Yes |
| 11.0 GB (12 GB card) | 3.15 GiB | 4.43 GiB (1.21 GiB in use before the solve) | Yes |

Peak memory does not depend on the cap. On the idle card the solve took 0.68 s per frame
under either cap (118 s and 112 s for the 150 frames, keypoints and export excluded), so a
60-second clip at 30 fps takes about 20 minutes. A cap emulates a smaller card's memory,
not its speed.

The released checkpoint does not carry `hand_pose_comps_ori` for the two heads: the model
sets both when it is built, as copies of a fixed identity matrix, and reads them nowhere.
The app's checkpoint check allows exactly those two keys to be missing.

## Decision

- **Fetched, never vendored.** SAM 3D Body's code is downloaded at a pinned commit, and
  its weights at a pinned revision, on first run, behind the licence screen. Both are
  listed in the model manifest with hashes and are verified before use. Neither enters
  this repository or the installer.
- **Checkpoint.** The ViT-H checkpoint is the default. The DINOv3 checkpoint downloads
  code from the network when the model is built and adds a second custom licence, so it
  is not used.
- **Gated download.** The app sends the user's own Hugging Face token with the download
  request. It reads the token from the standard Hugging Face login, or the user pastes it
  into the licence screen. A refusal is reported with a link to the page where access is
  requested. The app does not use third-party copies of the weights.
- **Body model.** MHR is loaded from its TorchScript file, which comes from the MHR
  release (Apache 2.0, not gated).
- **Inputs supplied by the app.** Person boxes come from the app's own detector, and the
  focal length defaults to the image diagonal. The optional detector, segmentation and
  field-of-view models that the SAM 3D Body repository can use are not installed.
- **Unneeded libraries are stubbed.** The inference path imports PyTorch Lightning, wandb
  and timm but uses only a few trivial pieces of them. The app supplies small stand-ins
  for those pieces before importing the fetched code, so none of the three is installed.
  This keeps network-capable and telemetry-capable libraries out of the app.
- **Loading.** The checkpoint is a pickle, which can run code when loaded. The app
  verifies it against its pin immediately before loading it.
- **Pinning a gated file.** The checkpoint is pinned by its SHA-256 and size, like every
  other downloaded file. Hugging Face shows the SHA-256 of a gated file only to accounts
  with access, so it was read once by such an account and confirmed by hashing the
  downloaded file. The app never needs the hash from Hugging Face at run time: it checks
  the download and the stored file against the pin in the manifest.
- **8 GB.** The solve runs in-process at batch size 1 with hands, at the precision the
  release configuration specifies. No reduced mode is built unless measurement with the
  released weights shows one is needed.

## Consequences

- ✅ No custom-licensed code or weights in the repository, and no AGPL, GPL or
  non-commercial dependency added.
- ✅ The solve fits an 8 GB card with room to spare: 4.43 GiB at peak with the released
  weights, other programs' 1.21 GiB included. To be confirmed on a real 8 GB card.
- ❌ A new user cannot solve until Meta approves their access request, which can take
  days. This is outside the app's control and is stated on the licence screen.
- ❌ The stand-ins are tied to the pinned commit. Moving to a newer commit means checking
  them again.
- ❌ The fetched code assumes CUDA, so a solve server needs a CUDA GPU.
- ❌ About 0.7 s per frame at batch size 1 on the idle 16 GB development card, so about
  20 minutes for a 60-second clip. Slower cards are to be measured. Batching is possible
  and is left until those measurements exist.

## Alternatives considered

1. Vendor the SAM 3D Body code — rejected. It would put custom-licensed code in an
   Apache 2.0 repository.
2. Install PyTorch Lightning, wandb and timm — rejected. Three large libraries, two of
   which can make network calls, for a few lines of use.
3. Download the weights from an ungated third-party copy — not taken. The licence allows
   redistribution, but going around the publisher's access process is the owner's
   decision, and a copy would have to be proven identical to the original.
4. Keypoint-only solving without SAM 3D Body — kept as the fallback the requirements
   describe if the licence terms change. Not built in this milestone.
