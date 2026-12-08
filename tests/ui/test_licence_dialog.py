import pytest
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog

from gotha.models import ModelStore
from gotha.ui.licence_dialog import LicenceDialog
from gotha.ui.i18n import set_language


@pytest.fixture
def dialog(qtbot, make_store):
    store = make_store(installed=False)
    dialog = LicenceDialog(list(store.manifest.values()))
    qtbot.addWidget(dialog)
    dialog.show()
    return dialog


def test_download_is_disabled_until_the_licences_are_accepted(dialog):
    assert not dialog.download_button.isEnabled()
    dialog.accept_box.setChecked(True)
    assert dialog.download_button.isEnabled()
    dialog.accept_box.setChecked(False)
    assert not dialog.download_button.isEnabled()


def test_download_accepts_and_cancel_rejects(qtbot, dialog):
    dialog.accept_box.setChecked(True)
    dialog.download_button.click()
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_cancel_rejects(dialog):
    dialog.cancel_button.click()
    assert dialog.result() == QDialog.DialogCode.Rejected


def test_each_model_shows_its_description_licence_training_data_and_size(dialog):
    first = dialog.boxes[0]
    assert first.description.text().startswith("The ")
    assert "Apache-2.0" in first.licence.text() and "https://example.org/licence/" in first.licence.text()
    assert first.training.text() == "Training data: Public data."
    assert first.size.text() == "Download size: 0 MB"
    assert len(dialog.boxes) == 5


def test_the_licence_link_opens_in_the_browser(dialog, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", opened.append)
    dialog.boxes[0].licence.linkActivated.emit("https://example.org/licence/x")
    assert opened == [QUrl("https://example.org/licence/x")]


def test_every_control_is_named_and_large_enough(dialog):
    for button in (dialog.download_button, dialog.cancel_button):
        assert button.accessibleName() == button.text()
        assert button.minimumHeight() >= 24 and button.minimumWidth() >= 24
    assert dialog.accept_box.text() and dialog.accept_box.minimumHeight() >= 24
    assert all(box.accessibleName() and box.accessibleDescription() for box in dialog.boxes)


def test_the_dialog_follows_a_language_switch(qapp, dialog):
    set_language(qapp, "ga")
    qapp.processEvents()
    assert dialog.windowTitle() == "Íoslódáil samhlacha"
    assert dialog.accept_box.text() == "Glacaim leis na ceadúnais seo"
    assert dialog.download_button.text() == "Íoslódáil"
    assert dialog.cancel_button.text() == "Cealaigh"
    assert dialog.boxes[0].training.text() == "Sonraí oiliúna: Public data."
    assert dialog.boxes[0].size.text() == "Méid na híoslódála: 0 MB"
    assert dialog.boxes[0].licence.text().startswith("Ceadúnas: ")


def test_model_texts_follow_the_language_and_unknown_ones_stay(qapp, qtbot):
    real = ModelStore().manifest
    dialog = LicenceDialog([real["mhr-lod1-torchscript"]])
    qtbot.addWidget(dialog)
    set_language(qapp, "ga")
    qapp.processEvents()
    box = dialog.boxes[0]
    assert box.description.text().startswith("An tsamhail choirp Meta Momentum Human Rig (MHR)")
    assert "Scaoilte faoi Apache-2.0 ag Meta" in box.training.text()
    set_language(qapp, "en")
    qapp.processEvents()
    assert box.description.text() == real["mhr-lod1-torchscript"].description
