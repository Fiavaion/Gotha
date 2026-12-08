"""The first-run licence screen: what will be downloaded, under which licence, and how large."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import QEvent, QUrl, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFrame,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from gotha.models import Model

_MB = 1_000_000


class _ModelBox(QFrame):
    """The description, licence link, training-data note and size of one model."""

    def __init__(self, model: Model, parent: QWidget) -> None:
        super().__init__(parent)
        self._model = model
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.description = QLabel(model.description)
        self.licence = QLabel()
        self.licence.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.licence.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.training = QLabel()
        self.size = QLabel()
        layout = QVBoxLayout(self)
        for label in (self.description, self.licence, self.training, self.size):
            label.setWordWrap(True)
            layout.addWidget(label)

    def retranslate(self) -> None:
        model = self._model
        self.licence.setText(
            self.tr('Licence: <a href="{1}">{0}</a>').format(escape(model.licence), escape(model.licence_url, quote=True))
        )
        self.training.setText(self.tr("Training data: {0}").format(model.training_data_note))
        megabytes = sum(f.size for f in model.files) / _MB
        self.size.setText(self.tr("Download size: {0} MB").format(f"{megabytes:.0f}"))
        self.setAccessibleName(model.id)
        self.setAccessibleDescription(self.description.text())


class LicenceDialog(QDialog):
    """Asks the person to accept the licences of `models` before they are downloaded."""

    def __init__(self, models: list[Model], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setMinimumWidth(520)
        self.intro = QLabel()
        self.intro.setWordWrap(True)
        self.boxes = [_ModelBox(model, self) for model in models]
        self.accept_box = QCheckBox()
        buttons = QDialogButtonBox()
        self.download_button = buttons.addButton("", QDialogButtonBox.ButtonRole.AcceptRole)
        self.cancel_button = buttons.addButton("", QDialogButtonBox.ButtonRole.RejectRole)
        self.download_button.setEnabled(False)
        self.download_button.setDefault(True)
        self.accept_box.toggled.connect(self.download_button.setEnabled)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.intro)
        for box in self.boxes:
            layout.addWidget(box)
        layout.addWidget(self.accept_box)
        layout.addWidget(buttons)
        self.setTabOrder(self.accept_box, self.download_button)
        self.setTabOrder(self.download_button, self.cancel_button)
        self.retranslate()

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("Download models"))
        self.intro.setText(
            self.tr(
                "Gotha needs these models to find keypoints in video. They are downloaded once from the "
                "internet and kept on this computer. This is the only time Gotha uses the internet."
            )
        )
        for box in self.boxes:
            box.retranslate()
        self.accept_box.setText(self.tr("I accept these licences"))
        self.download_button.setText(self.tr("Download"))
        self.cancel_button.setText(self.tr("Cancel"))
        for button in (self.download_button, self.cancel_button):
            button.setAccessibleName(button.text())
            button.setMinimumSize(96, 24)
        self.accept_box.setMinimumHeight(24)

    def changeEvent(self, event: QEvent) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)
