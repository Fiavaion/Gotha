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
    QLineEdit,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from gotha.models import Model
from gotha.ui.model_texts import translated

_MB = 1_000_000


class _ModelBox(QFrame):
    """The description, licence link, training-data note and size of one model."""

    def __init__(self, model: Model, parent: QWidget) -> None:
        super().__init__(parent)
        self._model = model
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.description = QLabel()
        self.licence = QLabel()
        self.licence.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.licence.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.training = QLabel()
        self.size = QLabel()
        labels = [self.description, self.licence, self.training, self.size]
        self.access = self.token_label = self.token_field = None
        if model.hf_access_page:
            self.access = QLabel()
            self.access.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            self.access.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
            self.token_label = QLabel()
            self.token_field = QLineEdit()
            self.token_field.setEchoMode(QLineEdit.EchoMode.Password)
            self.token_field.setMinimumHeight(24)
            self.token_label.setBuddy(self.token_field)
            labels.append(self.access)
        layout = QVBoxLayout(self)
        for label in labels:
            label.setWordWrap(True)
            layout.addWidget(label)
        if self.token_field is not None:
            layout.addWidget(self.token_label)
            layout.addWidget(self.token_field)

    @property
    def model(self) -> Model:
        return self._model

    def token(self) -> str | None:
        """The access token the person typed, or None to use the Hugging Face login."""
        return (self.token_field.text().strip() or None) if self.token_field is not None else None

    def retranslate(self) -> None:
        model = self._model
        self.description.setText(translated(model.description))
        self.licence.setText(
            self.tr('Licence: <a href="{1}">{0}</a>').format(escape(model.licence), escape(model.licence_url, quote=True))
        )
        self.training.setText(self.tr("Training data: {0}").format(translated(model.training_data_note)))
        megabytes = sum(f.size for f in model.files) / _MB
        self.size.setText(self.tr("Download size: {0} MB").format(f"{megabytes:.0f}"))
        if self.access is not None:
            self.access.setText(
                self.tr(
                    "Its publisher must approve your access before this model can be downloaded, and approval can "
                    'take days. <a href="{0}">Request access on Hugging Face</a>.'
                ).format(escape(model.hf_access_page, quote=True))
            )
            self.token_label.setText(self.tr("Hugging Face access token (optional)"))
            self.token_field.setAccessibleName(self.tr("Hugging Face access token for {0}").format(model.id))
            self.token_field.setAccessibleDescription(
                self.tr("Optional. Leave it empty to use the Hugging Face login on this computer. It is not saved.")
            )
            self.token_field.setToolTip(self.token_field.accessibleDescription())
        self.setAccessibleName(model.id)
        self.setAccessibleDescription(self.description.text())


class LicenceDialog(QDialog):
    """Asks the person to accept the licences of `models` before they are downloaded."""

    def __init__(self, models: list[Model], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setMinimumWidth(520)
        self.resize(560, 640)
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

        models = QWidget()
        column = QVBoxLayout(models)
        for box in self.boxes:
            column.addWidget(box)
        self.scroll = QScrollArea()  # five models are taller than a small screen
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidget(models)
        self.scroll.setMinimumHeight(240)
        layout = QVBoxLayout(self)
        layout.addWidget(self.intro)
        layout.addWidget(self.scroll, 1)
        layout.addWidget(self.accept_box)
        layout.addWidget(buttons)
        fields = [box.token_field for box in self.boxes if box.token_field is not None]
        for field, following in zip(fields, [*fields[1:], self.accept_box]):
            self.setTabOrder(field, following)
        self.setTabOrder(self.accept_box, self.download_button)
        self.setTabOrder(self.download_button, self.cancel_button)
        self.retranslate()

    def tokens(self) -> dict[str, str]:
        """The access tokens that were typed, by model id."""
        return {box.model.id: token for box in self.boxes if (token := box.token())}

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("Download models"))
        self.intro.setText(
            self.tr(
                "Gotha needs these models to find keypoints in video and to solve the body motion. They are "
                "downloaded once from the internet and kept on this computer. This is the only time Gotha uses "
                "the internet."
            )
        )
        self.scroll.setAccessibleName(self.tr("Models to download"))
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
