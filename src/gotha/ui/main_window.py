"""The main window: video with keypoints beside the 3D skeleton, with a transport row."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from gotha.skeleton import SkeletonAnimation
from gotha.ui.i18n import current_language, set_language
from gotha.ui.skeleton_view import SkeletonView
from gotha.ui.video_view import VideoView
from gotha.video import VideoReader

_MIN_TARGET = 24


class MainWindow(QMainWindow):
    import_requested = Signal(str)
    open_take_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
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

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance)
        self.play_button.clicked.connect(self.toggle_playback)
        self.slider.valueChanged.connect(self._show_frame)

        self._build_menus()
        self.set_clip(None)
        self.retranslate()

    def _build_menus(self) -> None:
        self.import_action = QAction(self)
        self.import_action.setShortcut(QKeySequence("Ctrl+I"))
        self.open_action = QAction(self)
        self.open_action.setShortcut(QKeySequence("Ctrl+O"))
        self.quit_action = QAction(self)
        self.quit_action.setShortcut(QKeySequence("Ctrl+Q"))
        self.about_action = QAction(self)
        self.import_action.triggered.connect(self._ask_import)
        self.open_action.triggered.connect(self._ask_open_take)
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
        self.language_menu.setTitle(self.tr("&Language"))
        self.language_actions["en"].setText(self.tr("English"))
        self.language_actions["ga"].setText(self.tr("Gaeilge"))
        self.help_menu.setTitle(self.tr("&Help"))
        self.about_action.setText(self.tr("&About Gotha"))
        self.slider.setAccessibleName(self.tr("Frame position"))
        self.slider.setToolTip(self.tr("Drag to scrub through the clip"))
        self.readout.setAccessibleName(self.tr("Current frame"))
        self.transport.setAccessibleName(self.tr("Playback controls"))
        self._update_play_button()
        self._update_readout()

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
            self.tr("Video files (*.mp4 *.mov *.mkv *.avi *.m4v);;All files (*)"),
        )
        if path:
            self.import_requested.emit(path)

    def _ask_open_take(self) -> None:
        path = QFileDialog.getExistingDirectory(self, self.tr("Open take"))
        if path:
            self.open_take_requested.emit(path)

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            self.tr("About Gotha"),
            self.tr(
                "Gotha turns video from cameras into body and hand animation for "
                "MetaHuman characters in Unreal Engine."
            ),
        )
