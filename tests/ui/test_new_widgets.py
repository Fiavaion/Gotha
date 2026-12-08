import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton

from gotha.ui.main_window import MainWindow


@pytest.fixture
def window(qtbot, store, detect):
    window = MainWindow(store=store, detect=detect)
    qtbot.addWidget(window)
    return window


def test_idle_state_is_ready_with_no_job_controls(window):
    assert window.status_label.text() == "Ready"
    assert window.status_label.accessibleDescription() == "Ready"
    assert not window.progress_bar.isVisible() and not window.cancel_button.isVisible()
    assert window.take_menu.title() == "&Take"
    assert not window.keypoints_action.isEnabled() and not window.cancel_action.isEnabled()


def test_new_controls_are_named_and_large_enough(window):
    assert window.progress_bar.accessibleName() == "Progress"
    assert window.status_label.accessibleName() == "Status"
    assert window.cancel_button.accessibleName() == "Cancel" and window.cancel_button.toolTip()
    assert window.cancel_button.minimumHeight() >= 24 and window.cancel_button.minimumWidth() >= 24
    assert window.progress_bar.minimumHeight() >= 24
    for button in window.findChildren(QPushButton):
        assert button.accessibleName(), button
    assert window.cancel_action.shortcut().toString() == "Esc"


def test_cancel_button_is_reachable_after_the_slider_in_tab_order(window):
    widget = window.slider.nextInFocusChain()
    while widget.focusPolicy() == Qt.FocusPolicy.NoFocus:
        widget = widget.nextInFocusChain()
    assert widget is window.cancel_button


def test_new_strings_follow_a_language_switch(qapp, window):
    window.language_actions["ga"].trigger()
    qapp.processEvents()
    assert window.take_menu.title() == "&Glacadh"
    assert window.keypoints_action.text() == "Aimsigh &príomhphointí"
    assert window.cancel_action.text() == "&Cealaigh"
    assert window.cancel_button.text() == "Cealaigh"
    assert window.cancel_button.accessibleName() == "Cealaigh"
    assert window.progress_bar.accessibleName() == "Dul chun cinn"
    assert window.status_label.accessibleName() == "Stádas"
    assert window.status_label.text() == "Réidh"
    assert window.status_label.accessibleDescription() == "Réidh"
