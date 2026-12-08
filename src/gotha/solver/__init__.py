"""The single-camera body and hands solve. Importable without PySide6, and without PyTorch until a solve runs."""

from gotha.solver.model_ids import SOLVE_MODELS
from gotha.solver.solve import solve_take

__all__ = ["SOLVE_MODELS", "solve_take"]
