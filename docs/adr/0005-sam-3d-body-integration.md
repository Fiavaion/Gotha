# ADR-0005: How SAM 3D Body is obtained and run

**Date:** 2026-12-08
**Status:** Accepted for the integration method. The memory figures are provisional until
they are measured with the released weights.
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
- **Pinning a gated file.** Hugging Face hides the SHA-256 of a gated file from accounts
  without access, but publishes the size of the file and the git id of its Git LFS
  pointer. The pointer is a fixed text made of the file's SHA-256 and size, so the
  manifest pins that id, and the app checks a download by computing the SHA-256 and size
  and rebuilding the pointer. The git id is a SHA-1, so this pin is weaker than a direct
  SHA-256 pin, though no practical way is known to forge a second file that matches it.
- **8 GB.** The solve runs in-process at batch size 1 with hands, at the precision the
  release configuration specifies. No reduced mode is built unless measurement with the
  released weights shows one is needed.

## Consequences

- ✅ No custom-licensed code or weights in the repository, and no AGPL, GPL or
  non-commercial dependency added.
- ✅ The solve fits an 8 GB card with room to spare, on the evidence so far.
- ❌ A new user cannot solve until Meta approves their access request, which can take
  days. This is outside the app's control and is stated on the licence screen.
- ❌ The stand-ins are tied to the pinned commit. Moving to a newer commit means checking
  them again.
- ❌ The fetched code assumes CUDA, so a solve server needs a CUDA GPU.
- ❌ About one second per frame at batch size 1 on the development card while it was
  shared with another program. Solve time is to be measured on an idle card and on 8 GB
  and 12 GB cards. Batching is possible and is left until those measurements exist.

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
