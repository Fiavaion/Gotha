"""The main window: video with keypoints beside the 3D skeleton, with a transport row."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QAccessible, QAccessibleEvent, QAction, QActionGroup, QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from gotha.errors import GothaError
from gotha.ingest import import_video as ingest_video
from gotha.keypoints import detect_keypoints
from gotha.keypoints.detector import MODEL_ID as DETECTOR_MODEL
from gotha.keypoints.pose import MODEL_ID as POSE_MODEL
from gotha.models import Model, ModelStore
from gotha.skeleton import SkeletonAnimation
from gotha.take import Take
from gotha.ui.errors import show_error
from gotha.ui.i18n import current_language, set_language
from gotha.ui.jobs import Job, Stage
from gotha.ui.library import create_take
from gotha.ui.licence_dialog import LicenceDialog
from gotha.ui.skeleton_view import SkeletonView
from gotha.ui.video_view import VideoView
from gotha.video import VideoReader

_MIN_TARGET = 24
_REQUIRED_MODELS = (DETECTOR_MODEL, POSE_MODEL)

Detect = Callable[..., None]


class MainWindow(QMainWindow):
    def __init__(
        self,
        parent: QWidget | None = None,
        store: ModelStore | None = None,
        detect: Detect = detect_keypoints,
    ) -> None:
        super().__init__(parent)
        self._store = store or ModelStore()
        self._detect = detect
        self._take: Take | None = None
        self._job: Job | None = None
        self._created: Take | None = None  # a take this window made for the running job
        self._status = "ready"
        self._stage_name = ""
        self._reader: VideoReader | None = None
        self._frame_count = 0
        self._playing = False

        self.video_view = VideoView()
        self.skeleton_view = SkeletonView()
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.video_view)
        splitter.addWidget(self.skeleton_view)
        splitter.setChildrenCollapsible(False)

        self.play_button = QPushButton()
        self.play_button.setMinimumSize(96, _MIN_TARGET)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimumSize(160, _MIN_TARGET)
        self.readout = QLabel()
        self.readout.setMinimumHeight(_MIN_TARGET)
        self.readout.setMinimumWidth(160)
        self.transport = QWidget()
        row = QHBoxLayout(self.transport)
        row.addWidget(self.play_button)
        row.addWidget(self.slider, 1)
        row.addWidget(self.readout)
        QShortcut(
            QKeySequence(Qt.Key.Key_Space),
            self.transport,
            self.toggle_playback,
            context=Qt.ShortcutContext.WidgetWithChildrenShortcut,
        )

        central = QWidget()
        column = QVBoxLayout(central)
        column.addWidget(splitter, 1)
        column.addWidget(self.transport)
        self.setCentralWidget(central)
        self.setTabOrder(self.skeleton_view, self.play_button)
        self.setTabOrder(self.play_button, self.slider)

        self.status_label = QLabel()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setMinimumSize(160, _MIN_TARGET)
        self.cancel_button = QPushButton()
        self.cancel_button.setMinimumSize(96, _MIN_TARGET)
        self.cancel_button.clicked.connect(self.cancel_job)
        bar = self.statusBar()
        bar.addWidget(self.status_label, 1)
        bar.addPermanentWidget(self.progress_bar)
        bar.addPermanentWidget(self.cancel_button)
        self.setTabOrder(self.slider, self.cancel_button)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)
        self.play_button.clicked.connect(self.toggle_playback)
        self.slider.valueChanged.connect(self._show_frame)

        self._build_menus()
        self.set_clip(None)
        self._update_actions()
        self.retranslate()

    def _build_menus(self) -> None:
        self.import_action = QAction(self)
        self.import_action.setShortcut(QKeySequence("Ctrl+I"))
        self.open_action = QAction(self)
        self.open_action.setShortcut(QKeySequence("Ctrl+O"))
        self.quit_action = QAction(self)
        self.quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        self.about_action = QAction(self)
        self.keypoints_action = QAction(self)
        self.cancel_action = QAction(self)
        self.cancel_action.setShortcut(QKeySequence(Qt.Key.Key_Escape))
        self.import_action.triggered.connect(self._ask_import)
        self.open_action.triggered.connect(self._ask_open_take)
        self.keypoints_action.triggered.connect(self.find_keypoints)
        self.cancel_action.triggered.connect(self.cancel_job)
        self.quit_action.triggered.connect(self.close)
        self.about_action.triggered.connect(self._show_about)

        self.language_actions: dict[str, QAction] = {}
        group = QActionGroup(self)
        group.setExclusive(True)
        for code in ("en", "ga"):
            action = QAction(self, checkable=True, checked=code == current_language())
            action.triggered.connect(lambda _checked, code=code: self._change_language(code))
            group.addAction(action)
            self.language_actions[code] = action

        self.file_menu = self.menuBar().addMenu("")
        self.file_menu.addActions([self.import_action, self.open_action])
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.quit_action)
        self.take_menu = self.menuBar().addMenu("")
        self.take_menu.addActions([self.keypoints_action, self.cancel_action])
        self.language_menu = self.menuBar().addMenu("")
        self.language_menu.addActions(list(self.language_actions.values()))
        self.help_menu = self.menuBar().addMenu("")
        self.help_menu.addAction(self.about_action)

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("Gotha"))
        self.file_menu.setTitle(self.tr("&File"))
        self.import_action.setText(self.tr("&Import video…"))
        self.open_action.setText(self.tr("&Open take…"))
        self.quit_action.setText(self.tr("&Quit"))
        self.take_menu.setTitle(self.tr("&Take"))
        self.keypoints_action.setText(self.tr("Find &keypoints"))
        self.cancel_action.setText(self.tr("&Cancel"))
        self.language_menu.setTitle(self.tr("&Language"))
        self.language_actions["en"].setText(self.tr("English"))
        self.language_actions["ga"].setText(self.tr("Gaeilge"))
        self.help_menu.setTitle(self.tr("&Help"))
        self.about_action.setText(self.tr("&About Gotha"))
        self.slider.setAccessibleName(self.tr("Frame position"))
        self.slider.setToolTip(self.tr("Drag to scrub through the clip"))
        self.readout.setAccessibleName(self.tr("Current frame"))
        self.transport.setAccessibleName(self.tr("Playback controls"))
        self.progress_bar.setAccessibleName(self.tr("Progress"))
        self.cancel_button.setText(self.tr("Cancel"))
        self.cancel_button.setAccessibleName(self.tr("Cancel"))
        self.cancel_button.setToolTip(self.tr("Stop the running job (Escape)"))
        self.status_label.setAccessibleName(self.tr("Status"))
        self._update_play_button()
        self._update_readout()
        self._update_status()

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def set_clip(
        self,
        reader: VideoReader | None,
        keypoints: np.ndarray | None = None,
        scores: np.ndarray | None = None,
        animation: SkeletonAnimation | None = None,
    ) -> None:
        """Show a clip. The caller keeps ownership of `reader` and closes it."""
        self.pause()
        self._reader = reader
        if reader is not None:
            self._frame_count, fps = reader.frame_count, reader.fps
        elif animation is not None:
            self._frame_count, fps = animation.frame_count, animation.fps
        else:
            self._frame_count, fps = 0, 1.0
        self._timer.setInterval(round(1000 / fps))
        self.video_view.set_source(reader, keypoints, scores)
        self.skeleton_view.set_animation(animation)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(self._frame_count - 1, 0))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.slider.setEnabled(self._frame_count > 0)
        self.play_button.setEnabled(self._frame_count > 0)
        self._update_readout()

    def _show_frame(self, index: int) -> None:
        self.video_view.set_frame(index)
        self.skeleton_view.set_frame(index)
        self._update_readout()

    def _advance(self) -> None:
        if self.slider.value() + 1 >= self._frame_count:
            self.pause()
        else:
            self.slider.setValue(self.slider.value() + 1)

    def toggle_playback(self) -> None:
        if self._playing:
            self.pause()
        elif self._frame_count > 0:
            if self.slider.value() + 1 >= self._frame_count:
                self.slider.setValue(0)
            self._playing = True
            self._timer.start()
            self._update_play_button()

    def pause(self) -> None:
        self._playing = False
        self._timer.stop()
        self._update_play_button()

    def _update_play_button(self) -> None:
        text = self.tr("Pause") if self._playing else self.tr("Play")
        self.play_button.setText(text)
        self.play_button.setAccessibleName(text)
        self.play_button.setToolTip(self.tr("Play or pause (Space)"))

    def _update_readout(self) -> None:
        if self._frame_count == 0:
            text = self.tr("No clip loaded")
        else:
            text = self.tr("Frame {0} of {1}").format(self.slider.value() + 1, self._frame_count)
        self.readout.setText(text)
        self.slider.setAccessibleDescription(text)

    def _change_language(self, code: str) -> None:
        set_language(QApplication.instance(), code)

    def _ask_import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("Import video"),
            "",
            self.tr("Video files (*.mp4 *.mov *.mkv *.avi *.m4v *.webm);;All files (*)"),
        )
        if path:
            self.import_video(path)

    def _ask_open_take(self) -> None:
        path = QFileDialog.getExistingDirectory(self, self.tr("Open take"))
        if path:
            self.open_take(path)

    @property
    def busy(self) -> bool:
        return self._job is not None

    def import_video(self, path: str | Path) -> None:
        """Make a take in the library from the clip, import it and find its keypoints."""
        path = Path(path)
        downloads = self._licence_downloads()
        if downloads is None:
            return
        try:
            take = create_take(path)
        except GothaError as error:
            show_error(self, error.code, error.message)
            return
        self._created = take
        stages = [
            Stage(
                self.tr("Importing video"),
                lambda progress: ingest_video(take, path, progress=progress),
                lambda: self._show_take(take),
            ),
            *downloads,
            self._keypoints_stage(take),
        ]
        self._start(stages)

    def open_take(self, folder: str | Path) -> None:
        try:
            take = Take.open(folder)
        except GothaError as error:
            show_error(self, error.code, error.message)
            return
        self._show_take(take)

    def find_keypoints(self) -> None:
        """Find the keypoints of the open take's first camera."""
        take = self._take
        if take is None:
            return
        downloads = self._licence_downloads()
        if downloads is None:
            return
        self._start([*downloads, self._keypoints_stage(take)])

    def cancel_job(self) -> None:
        if self._job is not None:
            self._job.cancel()

    def _keypoints_stage(self, take: Take) -> Stage:
        return Stage(
            self.tr("Finding keypoints"),
            lambda progress: self._detect(take, self._store, take.cameras[0].id, progress=progress),
            lambda: self._show_take(take),
        )

    def _licence_downloads(self) -> list[Stage] | None:
        """Download stages for the models that are not installed, after the person accepts their licences.

        Returns None when they decline. This dialog is the only way the app reaches the network."""
        missing = [m for m in map(self._store.model, _REQUIRED_MODELS) if not self._store.is_installed(m.id)]
        if not missing:
            return []
        dialog = LicenceDialog(missing, self)
        if dialog.exec() != LicenceDialog.DialogCode.Accepted:
            return None
        for model in missing:
            self._store.accept_licence(model.id)
        return [self._download_stage(model) for model in missing]

    def _download_stage(self, model: Model) -> Stage:
        return Stage(
            self.tr("Downloading {0}").format(model.id),
            lambda progress: self._store.fetch(model.id, progress),
        )

    def _start(self, stages: list[Stage]) -> None:
        job = Job(stages, self)
        job.stage_started.connect(self._stage_started)
        job.progress.connect(self._progress)
        job.finished.connect(self._finished)
        job.failed.connect(self._failed)
        job.cancelled.connect(self._cancelled)
        self._job = job
        self._status = "running"
        self._stage_name = stages[0].name
        self.progress_bar.setValue(0)
        self._update_actions()
        job.start()

    def _stage_started(self, name: str) -> None:
        self._stage_name = name
        self.progress_bar.setValue(0)
        self._update_status()

    def _progress(self, fraction: float) -> None:
        self.progress_bar.setValue(round(fraction * 100))

    def _finished(self) -> None:
        self._end_job("done")

    def _failed(self, code: str, message: str) -> None:
        self._end_job("failed")
        show_error(self, code, message)

    def _cancelled(self) -> None:
        self._end_job("cancelled")

    def _end_job(self, status: str) -> None:
        job, self._job = self._job, None
        job.wait()
        job.deleteLater()
        created, self._created = self._created, None
        if status != "done" and created is not None and not created.cameras:
            shutil.rmtree(created.folder)
        self._status = status
        self._update_actions()

    def _show_take(self, take: Take) -> None:
        """Show the take's first camera, with its keypoints when they have been found."""
        self._close_reader()
        self._take = take
        reader = keypoints = scores = None
        if take.cameras:
            camera = take.cameras[0]
            try:
                reader = VideoReader(take.folder / camera.proxy_file)
            except OSError as error:
                show_error(self, "video_unreadable", str(error))
            else:
                found = take.keypoints2d_dir / f"{camera.id}.npz"
                if found.is_file():
                    try:
                        with np.load(found) as data:
                            keypoints, scores = data["keypoints"], data["scores"]
                    except (OSError, ValueError, KeyError) as error:
                        show_error(self, "keypoints_unreadable", f"{found}: {error!r}")
        self._reader = reader
        self.set_clip(reader, keypoints, scores)
        if self._job is None:
            self._status = "ready"
        self._update_actions()

    def _close_reader(self) -> None:
        if self._reader is not None:
            self.video_view.set_source(None)
            self._reader.close()
            self._reader = None

    def _update_actions(self) -> None:
        busy = self.busy
        has_video = self._take is not None and bool(self._take.cameras)
        has_keypoints = has_video and (self._take.keypoints2d_dir / f"{self._take.cameras[0].id}.npz").is_file()
        self.import_action.setEnabled(not busy)
        self.open_action.setEnabled(not busy)
        self.keypoints_action.setEnabled(not busy and has_video and not has_keypoints)
        self.cancel_action.setEnabled(busy)
        self.cancel_button.setVisible(busy)
        self.progress_bar.setVisible(busy)
        self._update_status()

    def _update_status(self) -> None:
        text = {
            "ready": self.tr("Ready"),
            "running": self._stage_name,
            "done": self.tr("Finished"),
            "cancelled": self.tr("Cancelled"),
            "failed": self.tr("Failed"),
        }[self._status]
        if text != self.status_label.text():
            self.status_label.setText(text)
            self.status_label.setAccessibleDescription(text)
            QAccessible.updateAccessibility(QAccessibleEvent(self.status_label, QAccessible.Event.DescriptionChanged))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._job is not None:
            self._job.blockSignals(True)  # the outcome is no longer shown
            self._job.cancel()
            self._end_job("cancelled")
        self._close_reader()
        super().closeEvent(event)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            self.tr("About Gotha"),
            self.tr(
                "Gotha turns video from cameras into body and hand animation for "
                "MetaHuman characters in Unreal Engine."
            ),
        )
