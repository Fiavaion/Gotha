import threading
import time

import pytest
from PySide6.QtCore import QSettings

from gotha.ingest import import_video
from gotha.take import Take
from gotha.ui.jobs import Stage
from gotha.ui.licence_dialog import LicenceDialog
from gotha.ui.main_window import MainWindow

TIMEOUT = 30000


@pytest.fixture(autouse=True)
def errors(monkeypatch):
    """The error codes shown. A real message box is modal and would block the test."""
    shown = []
    monkeypatch.setattr("gotha.ui.main_window.show_error", lambda parent, code, detail: shown.append(code))
    return shown


@pytest.fixture
def make_window(qtbot, store, detect, solve, skeleton, export):
    def make(model_store=None):
        window = MainWindow(store=model_store or store, detect=detect, solve=solve, skeleton=skeleton, export=export)
        qtbot.addWidget(window)
        window.show()
        return window

    return make


@pytest.fixture
def window(make_window):
    return make_window()


def idle(qtbot, window):
    qtbot.waitUntil(lambda: not window.busy, timeout=TIMEOUT)


def has_overlay(window):
    return "2D keypoints" in window.video_view.accessibleDescription()


@pytest.fixture
def saved_take(tmp_path, clips):
    take = Take.create(tmp_path / "saved", "saved")
    import_video(take, clips["cfr"])
    return take


def test_import_shows_the_video_and_then_the_overlay(qtbot, window, detect, clips, library):
    detect.release.clear()
    window.import_video(clips["cfr"])
    qtbot.waitUntil(lambda: window.status_label.text() == "Finding keypoints", timeout=TIMEOUT)
    assert window.slider.maximum() == 49  # the 2 s clip at 25 fps: the video is already on show
    assert not has_overlay(window)
    assert window.busy and window.cancel_button.isVisible() and window.progress_bar.isVisible()
    detect.release.set()
    idle(qtbot, window)
    assert has_overlay(window)
    assert window.status_label.text() == f"Exported {library / 'cfr' / 'export' / 'cfr.fbx'}"
    assert not window.cancel_button.isVisible() and not window.progress_bar.isVisible()

    folder = library / "cfr"
    assert Take.open(folder).name == "cfr"
    assert sorted(path.name for path in (folder / "video").iterdir()) == ["cam01.mp4", "cam01.source.mp4"]
    assert (folder / "keypoints2d" / "cam01.npz").is_file()
    assert detect.calls == ["cam01"]


def test_importing_the_same_name_again_makes_a_second_take(qtbot, window, clips, library):
    for _ in range(2):
        window.import_video(clips["cfr"])
        idle(qtbot, window)
    assert sorted(path.name for path in library.iterdir()) == ["cfr", "cfr-2"]


def test_actions_that_start_a_job_are_disabled_while_one_runs(qtbot, window, detect, clips):
    detect.release.clear()
    window.import_video(clips["cfr"])
    qtbot.waitUntil(lambda: window.status_label.text() == "Finding keypoints", timeout=TIMEOUT)
    assert not window.import_action.isEnabled()
    assert not window.open_action.isEnabled()
    assert not window.keypoints_action.isEnabled()
    assert window.cancel_action.isEnabled()
    detect.release.set()
    idle(qtbot, window)
    assert window.import_action.isEnabled() and window.open_action.isEnabled()
    assert not window.cancel_action.isEnabled()


def test_cancel_keeps_the_imported_video(qtbot, window, detect, clips, library):
    detect.release.clear()
    window.import_video(clips["cfr"])
    qtbot.waitUntil(lambda: window.status_label.text() == "Finding keypoints", timeout=TIMEOUT)
    window.cancel_button.click()
    idle(qtbot, window)
    assert window.status_label.text() == "Cancelled"
    assert not has_overlay(window) and window.slider.maximum() == 49
    assert not (library / "cfr" / "keypoints2d" / "cam01.npz").exists()
    assert window.keypoints_action.isEnabled()


def test_a_failed_import_reports_its_code_and_leaves_no_take(qtbot, window, errors, tmp_path, library):
    window.import_video(tmp_path / "nope.mp4")
    idle(qtbot, window)
    assert errors == ["source_not_found"]
    assert window.status_label.text() == "Failed"
    assert list(library.iterdir()) == []


def test_an_unwritable_library_reports_its_code(qtbot, window, errors, tmp_path, clips):
    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    QSettings("Gotha", "Gotha").setValue("takes_dir", str(blocker))
    window.import_video(clips["cfr"])
    assert errors == ["library_unwritable"] and not window.busy


def test_open_take_without_keypoints_offers_to_find_them(qtbot, window, detect, saved_take):
    window.open_take(saved_take.folder)
    assert window.slider.maximum() == 49 and not has_overlay(window)
    assert window.keypoints_action.isEnabled()
    window.keypoints_action.trigger()
    idle(qtbot, window)
    assert has_overlay(window)
    assert window.keypoints_action.isEnabled()  # a damaged file is mended by finding the keypoints again
    assert detect.calls == ["cam01"]


def test_open_take_with_keypoints_shows_the_overlay(qtbot, window, detect, saved_take):
    detect(saved_take, None, "cam01", lambda fraction: None)
    window.open_take(saved_take.folder)
    assert has_overlay(window)
    assert window.keypoints_action.isEnabled()


def test_a_damaged_keypoints_file_can_be_found_again(qtbot, window, detect, saved_take, errors):
    (saved_take.keypoints2d_dir / "cam01.npz").write_bytes(b"damaged")
    window.open_take(saved_take.folder)
    assert errors == ["keypoints_unreadable"] and not has_overlay(window)
    assert window.keypoints_action.isEnabled()
    window.keypoints_action.trigger()
    idle(qtbot, window)
    assert has_overlay(window) and errors == ["keypoints_unreadable"]


def test_open_take_errors_are_reported(window, errors, tmp_path):
    window.open_take(tmp_path)
    assert errors == ["take_not_found"]


def test_open_take_with_a_missing_proxy_reports_it(window, errors, saved_take):
    (saved_take.folder / "video" / "cam01.mp4").unlink()
    window.open_take(saved_take.folder)
    assert errors == ["video_unreadable"]
    assert window.readout.text() == "No clip loaded"


def test_keypoints_action_needs_a_take_with_video(window, tmp_path):
    assert not window.keypoints_action.isEnabled()
    window.open_take(Take.create(tmp_path / "empty", "empty").folder)
    assert not window.keypoints_action.isEnabled()


def test_the_reader_is_closed_when_the_take_changes_and_when_the_window_closes(window, saved_take, tmp_path, clips):
    window.open_take(saved_take.folder)
    first = window._reader
    other = Take.create(tmp_path / "other", "other")
    import_video(other, clips["cfr"])
    window.open_take(other.folder)
    assert not first._capture.isOpened() and window._reader is not first
    second = window._reader
    window.close()
    assert not second._capture.isOpened()


def test_closing_the_window_mid_job_ends_the_thread(qtbot, make_window, detect, clips):
    window = make_window()
    detect.release.clear()
    window.import_video(clips["cfr"])
    qtbot.waitUntil(lambda: window.status_label.text() == "Finding keypoints", timeout=TIMEOUT)
    window.close()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=TIMEOUT)
    assert detect.exited.is_set()
    assert not window.busy


class TestLicence:
    def test_declining_starts_nothing_and_accepts_nothing(self, qtbot, make_window, make_store, monkeypatch, clips, library):
        store = make_store(installed=False)
        monkeypatch.setattr(LicenceDialog, "exec", lambda self: LicenceDialog.DialogCode.Rejected)
        window = make_window(store)
        window.import_video(clips["cfr"])
        assert not window.busy
        assert not library.exists() or list(library.iterdir()) == []
        assert not (store.root / "accepted.json").exists()
        assert not any(store.licence_accepted(model_id) for model_id in store.manifest)

    def test_accepting_downloads_the_models_then_finds_keypoints(
        self, qtbot, make_window, make_store, server, monkeypatch, detect, clips
    ):
        store = make_store(installed=False)
        shown = []

        def accept(dialog):
            shown.append([box.description.text() for box in dialog.boxes])
            dialog.boxes[-1].token_field.setText(server.token)
            return LicenceDialog.DialogCode.Accepted

        monkeypatch.setattr(LicenceDialog, "exec", accept)
        window = make_window(store)
        window.import_video(clips["cfr"])
        idle(qtbot, window)
        assert len(shown) == 1 and len(shown[0]) == 5
        assert all(store.licence_accepted(model_id) and store.is_installed(model_id) for model_id in store.manifest)
        assert sorted(server.requests) == sorted(f"/{model_id}" for model_id in store.manifest)
        assert has_overlay(window)

    def test_installed_models_show_no_dialog(self, qtbot, window, monkeypatch, clips, server):
        monkeypatch.setattr(LicenceDialog, "exec", lambda self: pytest.fail("dialog shown"))
        window.import_video(clips["cfr"])
        idle(qtbot, window)
        assert server.requests == []
        assert has_overlay(window)

    def test_find_keypoints_asks_too(self, qtbot, make_window, make_store, monkeypatch, saved_take, server):
        store = make_store(installed=False)
        monkeypatch.setattr(LicenceDialog, "exec", lambda self: LicenceDialog.DialogCode.Rejected)
        window = make_window(store)
        window.open_take(saved_take.folder)
        window.keypoints_action.trigger()
        assert not window.busy and server.requests == []


def slow_stage(entered, finished):
    """A stage that needs 300 ms to notice a cancel."""

    def run(progress):
        entered.set()
        try:
            time.sleep(0.3)
            progress(0.5)  # raises once the job is cancelled
        finally:
            finished.set()

    return Stage("Slow stage", run)


def test_closing_during_a_job_waits_for_it_without_blocking(qtbot, window):
    entered, finished = threading.Event(), threading.Event()
    window._start([slow_stage(entered, finished)])
    qtbot.waitUntil(entered.is_set, timeout=TIMEOUT)
    job = window._job
    running_at_close = []
    real_close_event = window.closeEvent

    def close_event(event):
        running_at_close.append(job.running)
        real_close_event(event)

    window.closeEvent = close_event
    started = time.perf_counter()
    window.close()
    assert time.perf_counter() - started < 0.2
    assert running_at_close == [True]
    assert window.isVisible() and window.status_label.text() == "Stopping…"
    assert not window.cancel_action.isEnabled() and not window.import_action.isEnabled()
    window.close()  # a second request changes nothing
    assert window.isVisible()
    qtbot.waitUntil(lambda: not window.isVisible(), timeout=TIMEOUT)
    assert finished.is_set() and window._job is None
    assert running_at_close == [True, True, False]  # the last close came after the thread had ended


def test_closing_without_a_job_closes_at_once(window):
    window.close()
    assert not window.isVisible()
