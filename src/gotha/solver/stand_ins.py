"""Stand-ins for the few names the fetched SAM 3D Body code imports from PyTorch Lightning and timm.

Inference uses only these trivial pieces, so neither library (nor wandb, which only Lightning's logger
would use) is installed (docs/adr/0005-sam-3d-body-integration.md). Tied to the pinned commit.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Iterable

import torch
from torch import nn


class LightningModule(nn.Module):
    def save_hyperparameters(self, *args, **kwargs) -> None:
        pass

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device


class _TrainingOnly:
    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("Training is not supported: this is a stand-in for a PyTorch Lightning class.")


def _rank_zero_only(function):
    return function


def _drop_path(x: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    if training and drop_prob > 0.0:
        raise RuntimeError("Training is not supported: drop path is a stand-in for timm's.")
    return x


def _to_2tuple(value):
    return tuple(value) if isinstance(value, Iterable) else (value, value)


def _module(name: str, **names) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__dict__.update(names)
    return module


def install() -> None:
    """Register the stand-in modules, unless a module of that name is already imported."""
    loggers = _module("pytorch_lightning.loggers", TensorBoardLogger=_TrainingOnly, WandbLogger=_TrainingOnly)
    callbacks = _module("pytorch_lightning.callbacks", ModelCheckpoint=_TrainingOnly)
    utilities = _module("pytorch_lightning.utilities", rank_zero_only=_rank_zero_only)
    lightning = _module(
        "pytorch_lightning", LightningModule=LightningModule, loggers=loggers, callbacks=callbacks, utilities=utilities,
    )
    layers = _module(
        "timm.models.layers", drop_path=_drop_path, to_2tuple=_to_2tuple, trunc_normal_=nn.init.trunc_normal_,
    )
    models = _module("timm.models", layers=layers)
    timm = _module("timm", models=models)
    for module in (lightning, loggers, callbacks, utilities, timm, models, layers):
        sys.modules.setdefault(module.__name__, module)
