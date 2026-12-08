"""Write stand-in SAM 3D Body ViT-H weights: RANDOM weights in the release layout.

The released ViT-H weights are gated and may not be installed. These stand-ins exist only to exercise
the code path (loading, inference on the GPU, the solve, the export) until they are. They prove nothing
about motion: a solve with them produces meaningless poses.

    uv run python tools/standin_weights.py <folder>

Needs `gotha models fetch mhr-lod1-torchscript sam-3d-body-code` first. Writes into <folder>:
- models/sam-3d-body-vith/model.ckpt: a checkpoint dict with "state_dict", without the MHR buffers,
  which are built from mhr_model.pt;
- models/sam-3d-body-vith/model_config.yaml: an assumed reconstruction of the gated release config,
  setting only the keys the inference code reads;
- manifest.json: the app's manifest with its sam-3d-body-vith entry pinned to these two files.

Use them with ModelStore(<folder>/models, shared=<the installed models folder>, manifest=<folder>/manifest.json),
or set GOTHA_STANDIN=<folder> for the tests that accept stand-in weights.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from gotha.models import ModelStore
from gotha.models.store import _MANIFEST, _sha256_of
from gotha.solver import body_model, stand_ins
from gotha.solver.model_ids import SAM3D_CODE, SAM3D_WEIGHTS
from gotha.solver.sam3d import CODE_DIR, import_verified

CONFIG = """\
# Assumed stand-in config: the released one is gated. Only keys the inference code reads are set.
MODEL:
  IMAGE_SIZE: [512, 512]
  IMAGE_MEAN: [0.485, 0.456, 0.406]
  IMAGE_STD: [0.229, 0.224, 0.225]
  BACKBONE:
    TYPE: vit_hmr_512_384
    FLASH_ATTN: false
  PERSON_HEAD:
    POSE_TYPE: mhr
    CAMERA_TYPE: perspective
  MHR_HEAD:
    MHR_MODEL_PATH: ""
    MLP_DEPTH: 2
    MLP_CHANNEL_DIV_FACTOR: 1
  CAMERA_HEAD:
    MLP_DEPTH: 2
    MLP_CHANNEL_DIV_FACTOR: 1
    DEFAULT_SCALE_FACTOR_HAND: 1.0
  PROMPT_ENCODER:
    ENABLE: true
    MAX_NUM_CLICKS: 4
    PROMPT_KEYPOINTS: mhr70
    MASK_EMBED_TYPE: v1
    MASK_PROMPT: v1
  DECODER:
    TYPE: sam
    DIM: 1024
    DEPTH: 6
    HEADS: 8
    DIM_HEAD: 64
    MLP_DIM: 1024
    LAYER_SCALE_INIT: 0.0
    DROP_RATE: 0.0
    ATTN_DROP_RATE: 0.0
    DROP_PATH_RATE: 0.0
    FFN_TYPE: origin
    ENABLE_TWOWAY: false
    REPEAT_PE: true
    FROZEN: false
    CONDITION_TYPE: cliff
    USE_INTRIN_CENTER: false
    DO_INTERM_PREDS: true
    DO_KEYPOINT_TOKENS: true
    KEYPOINT_TOKEN_UPDATE: true
    DO_KEYPOINT3D_TOKENS: true
    DO_HAND_DETECT_TOKENS: true
TRAIN:
  USE_FP16: false
  FP16_TYPE: float16
"""


def write_standin(folder: Path, store: ModelStore) -> Path:
    """Write the stand-in weights, config and manifest into `folder`; returns the manifest."""
    code = store.verified_path(SAM3D_CODE, CODE_DIR)
    mhr = store.verified_path(body_model.MODEL_ID, body_model.FILE)
    target = folder / "models" / SAM3D_WEIGHTS
    target.mkdir(parents=True, exist_ok=True)
    config = target / "model_config.yaml"
    config.write_text(CONFIG, encoding="utf-8", newline="\n")
    stand_ins.install()
    os.environ["MOMENTUM_ENABLED"] = "1"  # the fetched code then uses the TorchScript MHR
    sys.dont_write_bytecode = True  # keep the verified code tree unchanged
    meta_arch, config_module = import_verified(code, (f"{CODE_DIR}.models.meta_arch", f"{CODE_DIR}.utils.config"))
    cfg = config_module.get_config(str(config))
    cfg.defrost()
    cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(mhr)
    cfg.freeze()
    torch.manual_seed(0)
    model = meta_arch.SAM3DBody(cfg)
    model.backbone.init_weights()  # keeps random ViT activations finite, also in fp16
    checkpoint = target / "model.ckpt"
    torch.save({"state_dict": {key: value for key, value in model.state_dict().items() if ".mhr." not in key}}, checkpoint)

    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    for entry in manifest["models"]:
        if entry["id"] == SAM3D_WEIGHTS:
            entry["description"] = "STAND-IN: random weights in the SAM 3D Body ViT-H layout, not the release."
            entry["training_data_note"] = "None: random weights."
            for item in entry["files"]:
                path = target / item["path"]
                for pin in ("sha256", "git_sha1", "lfs_pointer_sha1"):
                    item.pop(pin, None)
                item.update(sha256=_sha256_of(path), size=path.stat().st_size)
    out = folder / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="where to write the stand-in models and manifest")
    folder = parser.parse_args(argv).folder.resolve()
    manifest = write_standin(folder, ModelStore())
    print(f"wrote RANDOM stand-in weights to {folder / 'models' / SAM3D_WEIGHTS} and {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
