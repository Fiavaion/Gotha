"""The MHR body model, from its TorchScript release file, as a NumPy skeleton function."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from gotha.models import ModelStore
from gotha.solver.model_ids import MHR as MODEL_ID

FILE = "mhr_model.pt"
EXPRESSION_COUNT = 72


class MhrSkeleton:
    """Skeleton state (B, 127, 8) for shape (B, 45) and model parameters (B, 204), with correctives."""

    model_id = MODEL_ID

    def __init__(self, store: ModelStore, device: str) -> None:
        path = store.verified_path(MODEL_ID, FILE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # torch.jit.load is deprecated; the release is TorchScript
            self._model = torch.jit.load(str(path), map_location=device)
        self._device = device

    def __call__(self, shape: np.ndarray, model_params: np.ndarray) -> np.ndarray:
        def tensor(values: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float32, device=self._device)

        expression = torch.zeros(len(model_params), EXPRESSION_COUNT, device=self._device)
        with torch.no_grad():
            _, skeleton = self._model(tensor(shape), tensor(model_params), expression, apply_correctives=True)
        return skeleton.cpu().numpy()
