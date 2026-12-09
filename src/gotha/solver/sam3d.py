"""SAM 3D Body (ViT-H) on one frame at a time, from its fetched code and gated weights.

See docs/adr/0005-sam-3d-body-integration.md. Every file is verified against the manifest before its code is
imported or its pickle is loaded. The fetched code assumes CUDA.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import sys
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import torch

from gotha.errors import GothaError
from gotha.models import ModelStore
from gotha.solver import body_model, stand_ins
from gotha.solver.model_ids import SAM3D_CODE as CODE_ID
from gotha.solver.model_ids import SAM3D_WEIGHTS as WEIGHTS_ID

CODE_DIR = "sam_3d_body"
_PRECISION = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}
# The two MHR heads hold the body model's own buffers. They are built from mhr_model.pt, which the config
# points at (MHR_MODEL_PATH), so a checkpoint need not carry them. Batch-norm step counters are not weights
# and are unused in inference; the fetched loader skips them too. Every other model key must be in it.
_FROM_MHR_FILE = ("head_pose.mhr.", "head_pose_hand.mhr.")
_COUNTER = "num_batches_tracked"
# Set when the model is built, as a copy of the head's fixed identity hand_pose_comps, and read nowhere: the
# released checkpoint does not carry them.
_BUILT_BY_MODEL = frozenset({"head_pose.hand_pose_comps_ori", "head_pose_hand.hand_pose_comps_ori"})


@dataclass(frozen=True)
class Prediction:
    shape_params: np.ndarray  # (45,)
    model_params: np.ndarray  # (204,) laid out as in gotha.solver.parameters; the translation [0:3] is 0
    camera_translation: np.ndarray  # (3,) metres, camera frame (MHR's frame with y and z negated)
    focal_length: float  # pixels


def check_checkpoint(model_keys: Iterable[str], checkpoint_keys: Iterable[str]) -> None:
    """Refuse a checkpoint that would leave part of the model at its random initial weights, or that holds
    weights the model has no place for."""
    model_keys, checkpoint_keys = set(model_keys), set(checkpoint_keys)
    missing = sorted(
        key for key in model_keys - checkpoint_keys - _BUILT_BY_MODEL
        if not key.startswith(_FROM_MHR_FILE) and not key.endswith(_COUNTER)
    )
    unexpected = sorted(checkpoint_keys - model_keys)
    if missing or unexpected:
        raise GothaError(
            "model_unsupported",
            f"The SAM 3D Body checkpoint does not fit the model: {len(missing)} weights missing {missing[:3]}, "
            f"{len(unexpected)} not used {unexpected[:3]}. It was not used.",
        )


def import_verified(code: Path, names: Iterable[str]) -> list[ModuleType]:
    """Import `names` from the verified package folder `code`, with nothing else reachable beside it, then take
    its parent off sys.path again; the package stays importable through sys.modules."""
    folder = code.parent
    if [path.name for path in folder.iterdir()] != [code.name]:
        raise GothaError(
            "model_unsupported",
            f"{folder} holds files other than the verified {code.name} folder, so none of it was imported. "
            f"Remove them, or delete the folder and run: gotha models fetch {CODE_ID}",
        )
    sys.path.insert(0, str(folder))
    try:
        return [importlib.import_module(name) for name in names]
    finally:
        sys.path.remove(str(folder))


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
        writes_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # keep the verified tree unchanged
        try:
            with _quiet():
                package, meta_arch, config_module = import_verified(
                    code, (CODE_DIR, f"{CODE_DIR}.models.meta_arch", f"{CODE_DIR}.utils.config"),
                )
                cfg = config_module.get_config(str(config))
                cfg.defrost()
                cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = str(mhr)
                cfg.freeze()
                model = meta_arch.SAM3DBody(cfg)  # converts the backbone to the precision the config specifies
                checkpoint = store.verified_path(WEIGHTS_ID, "model.ckpt")  # verified immediately before unpickling
                state = torch.load(checkpoint, map_location="cpu", weights_only=False)
                state = state.get("state_dict", state)
                check_checkpoint(model.state_dict().keys(), state.keys())
                model.load_state_dict(state, strict=False)  # only the MHR buffers may be absent, as checked
                self.estimator = package.SAM3DBodyEstimator(model.to("cuda").eval(), cfg)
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
