"""Run a list of stages in order on a background thread, reporting to the GUI thread."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import NamedTuple

from PySide6.QtCore import QObject, Qt, QThread, Signal

from gotha.errors import GothaError

Progress = Callable[[float], None]


class Stage(NamedTuple):
    name: str
    run: Callable[[Progress], None]
    done: Callable[[], None] | None = None  # called on the GUI thread when the stage has finished


class _Cancelled(Exception):
    """Raised by the progress callback so that the running stage stops at its next tick."""


class _Worker(QObject):
    stage_started = Signal(int)
    progress = Signal(float)
    stage_finished = Signal(int)
    finished = Signal()
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, stages: list[Stage]) -> None:
        super().__init__()
        self._stages = stages
        self.cancel_requested = threading.Event()

    def _check(self) -> None:
        if self.cancel_requested.is_set():
            raise _Cancelled

    def _tick(self, fraction: float) -> None:
        self._check()
        self.progress.emit(fraction)

    def run(self) -> None:
        try:
            for index, stage in enumerate(self._stages):
                self._check()
                self.stage_started.emit(index)
                stage.run(self._tick)
                self.stage_finished.emit(index)
        except _Cancelled:
            self.cancelled.emit()
        except GothaError as error:
            self.failed.emit(error.code, error.message)
        except Exception as error:  # noqa: BLE001 - any stage failure must reach the GUI
            self.failed.emit("unexpected", str(error) or type(error).__name__)
        else:
            self.finished.emit()


class Job(QObject):
    """Runs `stages` on its own thread. All signals arrive on the GUI thread.

    `stage_started(name)`, `progress(fraction within the stage)`, then exactly one of `finished()`,
    `failed(code, message)` or `cancelled()`."""

    stage_started = Signal(str)
    progress = Signal(float)
    finished = Signal()
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(self, stages: list[Stage], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._stages = stages
        self._worker = _Worker(stages)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        for signal in (self._worker.finished, self._worker.failed, self._worker.cancelled):
            signal.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)  # the GUI thread may be waiting
        self._worker.stage_started.connect(self._stage_started)
        self._worker.stage_finished.connect(self._stage_finished)
        self._worker.progress.connect(self.progress)
        self._worker.finished.connect(self.finished)
        self._worker.failed.connect(self.failed)
        self._worker.cancelled.connect(self.cancelled)

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        self._worker.cancel_requested.set()

    def wait(self) -> None:
        """Block until the thread has ended."""
        self._thread.wait()

    @property
    def running(self) -> bool:
        return self._thread.isRunning()

    def _stage_started(self, index: int) -> None:
        self.stage_started.emit(self._stages[index].name)

    def _stage_finished(self, index: int) -> None:
        if (done := self._stages[index].done) is not None:
            done()
