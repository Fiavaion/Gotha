"""SAM 3D Body (ViT-H) on one frame at a time, from its fetched code and gated weights.

See docs/adr/0005-sam-3d-body-integration.md. Every file is verified against the manifest before its code is
imported or its pickle is loaded. The fetched code assumes CUDA.
"""

from __future__ import annotations

import contextlib
import io
import os
import sys
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch

from gotha.errors import GothaError
from gotha.models import ModelStore
from gotha.solver import body_model, stand_ins
from gotha.solver.model_ids import SAM3D_CODE as CODE_ID
from gotha.solver.model_ids import SAM3D_WEIGHTS as WEIGHTS_ID

CODE_DIR = "sam_3d_body"
_PRECISION = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}


@dataclass(frozen=True)
class Prediction:
    shape_params: np.ndarray  # (45,)
    model_params: np.ndarray  # (204,) [0:3] translation (0), [3:6] XYZ Euler, [6:136] joints, [136:204] scales
    camera_translation: np.ndarray  # (3,) metres, camera frame (MHR's frame with y and z negated)
    focal_length: float  # pixels


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    """Keep the fetched code's prints and warnings out of the app's output."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


class Sam3dBody:
    model_ids = (CODE_ID, WEIGHTS_ID, body_model.MODEL_ID)
    hands = True

    def __init__(self, store: ModelStore) -> None:
        if not torch.cuda.is_available():
            raise GothaError("gpu_required", "SAM 3D Body needs an NVIDIA graphics card with CUDA.")
        code = store.verified_path(CODE_ID, CODE_DIR)
        mhr = store.verified_path(body_model.MODEL_ID, body_model.FILE)
        config = store.verified_path(WEIGHTS_ID, "model_config.yaml")
        stand_ins.install()
        os.environ["MOMENTUM_ENABLED"] = "1"  # the fetched code then uses the TorchScript MHR
        if str(code.parent) not in sys.path:
            sys.path.insert(0, str(code.parent))
        writes_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # keep the verified tree unchanged
        try:
            with _quiet():
                from sam_3d_body import SAM3DBodyEstimator
                from sam_3d_body.models.meta_arch import SAM3DBody
                from sam_3d_body.utils.checkpoint import load_state_dict
                from sam_3d_body.utils.config import get_config

                cfg = get_config(str(config))
                cfg.defrost()
                cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(mhr)
                cfg.freeze()
                model = SAM3DBody(cfg)  # converts the backbone to the precision the config specifies
                checkpoint = store.verified_path(WEIGHTS_ID, "model.ckpt")  # verified immediately before unpickling
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                load_state_dict(model, state.get("state_dict", state), strict=False)
                self.estimator = SAM3DBodyEstimator(model.to("cuda").eval(), cfg)
        finally:
            sys.dont_write_bytecode = writes_bytecode
        self.precision = _PRECISION[model.backbone_dtype]

    def infer(self, frame_rgb: np.ndarray, box: np.ndarray) -> Prediction:
        """One person, inside `box` (x1, y1, x2, y2 in pixels), with hands. Focal length is the image diagonal."""
        with _quiet():
            person = self.estimator.process_one_image(
                frame_rgb, bboxes=np.asarray(box, dtype=np.float32).reshape(1, 4), inference_type="full",
            )[0]
        return Prediction(
            np.asarray(person["shape_params"], dtype=np.float32),
            np.asarray(person["mhr_model_params"], dtype=np.float32),
            np.asarray(person["pred_cam_t"], dtype=np.float32),
            float(person["focal_length"]),
        )
