import pytest
from PySide6.QtWidgets import QFileDialog, QPushButton, QSlider

from gotha.ui.i18n import current_language
from gotha.ui.main_window import MainWindow
from gotha.ui.skeleton_view import SkeletonView
from gotha.ui.video_view import VideoView


@pytest.fixture
def window(qtbot, reader, keypoints, animation):
    window = MainWindow()
    qtbot.addWidget(window)
    window.set_clip(reader, *keypoints, animation)
    return window


def switch_language(qapp, window, code):
    window.language_actions[code].trigger()
    qapp.processEvents()  # Qt posts LanguageChange to the top-level widgets


def test_empty_state_has_instruction_and_disabled_transport(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.readout.text() == "No clip loaded"
    assert "Import video" in window.video_view.accessibleDescription()
    assert not window.play_button.isEnabled() and not window.slider.isEnabled()


def test_slider_readout_and_views_stay_in_step(window):
    assert window.readout.text() == "Frame 1 of 60"
    window.slider.setValue(12)
    assert window.readout.text() == "Frame 13 of 60"
    assert "frame 13 of 60" in window.video_view.accessibleDescription()
    assert "frame 13 of 60" in window.skeleton_view.accessibleDescription()
    assert window.slider.accessibleDescription() == "Frame 13 of 60"


def test_play_advances_and_pause_stops(qtbot, window):
    window.toggle_playback()
    assert window.play_button.text() == "Pause"
    qtbot.waitUntil(lambda: window.slider.value() >= 3, timeout=3000)
    window.toggle_playback()
    assert window.play_button.text() == "Play"
    stopped = window.slider.value()
    qtbot.wait(150)
    assert window.slider.value() == stopped


def test_playback_stops_at_the_last_frame(qtbot, window):
    window.slider.setValue(58)
    window.toggle_playback()
    qtbot.waitUntil(lambda: window.play_button.text() == "Play", timeout=3000)
    assert window.slider.value() == 59


def test_switching_language_retranslates_without_recreating(qapp, window):
    window.slider.setValue(4)
    switch_language(qapp, window, "ga")
    assert current_language() == "ga"
    assert window.file_menu.title() == "&Comhad"
    assert window.help_menu.title() == "Ca&bhair"
    assert window.import_action.text() == "&Iompórtáil físeán…"
    assert window.play_button.text() == "Seinn"
    assert window.readout.text() == "Fráma 5 as 60"
    assert window.video_view.accessibleName() == "Físeán"
    assert window.skeleton_view.accessibleName() == "Cnámharlach 3T"
    switch_language(qapp, window, "en")
    assert current_language() == "en"
    assert window.file_menu.title() == "&File"
    assert window.play_button.text() == "Play"
    assert window.readout.text() == "Frame 5 of 60"


def test_language_choice_survives_a_new_window(qapp, qtbot, window):
    switch_language(qapp, window, "ga")
    again = MainWindow()
    qtbot.addWidget(again)
    assert again.language_actions["ga"].isChecked()
    assert not again.language_actions["en"].isChecked()
    assert again.play_button.text() == "Seinn"


def test_every_control_and_action_is_named(window):
    for widget in (*window.findChildren(QPushButton), *window.findChildren(QSlider)):
        assert widget.accessibleName(), widget
    assert window.readout.accessibleName()
    for widget in (window.video_view, window.skeleton_view):
        assert widget.accessibleName() and widget.accessibleDescription(), widget
    for menu in window.menuBar().findChildren(type(window.file_menu)):
        assert menu.title()
        for action in menu.actions():
            assert action.isSeparator() or action.text()


def test_controls_meet_minimum_target_size(window):
    for widget in (window.play_button, window.slider, window.readout):
        assert widget.minimumHeight() >= 24 and widget.minimumWidth() >= 24


def test_shortcuts_are_registered(window):
    assert window.import_action.shortcut().toString() == "Ctrl+I"
    assert window.open_action.shortcut().toString() == "Ctrl+O"
    assert window.quit_action.shortcut().toString() == "Ctrl+Q"


def test_menu_actions_pass_the_chosen_path_on(window, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("clip.mp4", ""))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a, **k: "take01")
    imported, opened = [], []
    monkeypatch.setattr(window, "import_video", imported.append)
    monkeypatch.setattr(window, "open_take", opened.append)
    window.import_action.trigger()
    window.open_action.trigger()
    assert imported == ["clip.mp4"] and opened == ["take01"]


def test_cancelled_dialog_starts_nothing(window, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    monkeypatch.setattr(window, "import_video", lambda path: pytest.fail("import started"))
    window.import_action.trigger()


def test_window_contains_both_views(window):
    assert window.findChildren(VideoView) and window.findChildren(SkeletonView)
