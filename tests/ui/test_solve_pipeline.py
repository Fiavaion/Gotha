import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import QSettings, QUrl
from PySide6.QtGui import QDesktopServices

from gotha import mhr
from gotha.errors import GothaError
from gotha.ingest import import_video
from gotha.take import Take
from gotha.ui.licence_dialog import LicenceDialog
from gotha.ui.main_window import MainWindow
from gotha.ui.solved import load_animation

TIMEOUT = 30000
GATED_MODEL = "sam-3d-body-vith"  # the model that conftest.py makes need a Hugging Face token
ACCESS_PAGE = "https://example.org/access/sam-3d-body-vith"
SOLVE_MODELS = ("mhr-lod1-torchscript", "sam-3d-body-code", GATED_MODEL)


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


@pytest.fixture
def saved_take(tmp_path, clips):
    take = Take.create(tmp_path / "saved", "saved")
    import_video(take, clips["cfr"])
    return take


@pytest.fixture
def keypointed_take(saved_take, detect):
    detect(saved_take, None, "cam01", lambda fraction: None)
    return saved_take


@pytest.fixture
def solved_take(keypointed_take, solve):
    solve(keypointed_take, None, "cam01", lambda fraction: None)
    return keypointed_take


@pytest.fixture
def exported_take(solved_take, export):
    export(solved_take, None, lambda fraction: None)
    return solved_take


def idle(qtbot, window):
    qtbot.waitUntil(lambda: not window.busy, timeout=TIMEOUT)


def wait_for_stage(qtbot, window, text):
    qtbot.waitUntil(lambda: window.status_label.text().startswith(text), timeout=TIMEOUT)


def has_overlay(window):
    return "2D keypoints" in window.video_view.accessibleDescription()


def has_skeleton(window):
    return "Skeleton at frame" in window.skeleton_view.accessibleDescription()


def accepting(token=None):
    def accept(dialog):
        if token is not None:
            dialog.boxes[-1].token_field.setText(token)
        return LicenceDialog.DialogCode.Accepted

    return accept


def uninstall_solve_models(store):
    for model_id in SOLVE_MODELS:
        shutil.rmtree(store.root / model_id)


def test_the_four_stages_run_in_order_and_each_result_appears(qtbot, window, detect, solve, skeleton, export, clips, library):
    solve.release.clear()
    skeleton.release.clear()
    window.import_video(clips["cfr"])
    wait_for_stage(qtbot, window, "Solving")
    assert has_overlay(window) and not has_skeleton(window) and window.summary_label.text() == ""
    solve.release.set()
    wait_for_stage(qtbot, window, "Reading the MetaHuman skeleton")
    assert "Unreal Engine" in window.status_label.text() and "half a minute" in window.status_label.text()
    assert has_skeleton(window) and export.calls == []
    assert window.summary_label.text() == "Solved 50 frames in 187 s. Peak graphics memory on the card, all programs included: 5.4 GB."
    skeleton.release.set()
    idle(qtbot, window)
    exported = library / "cfr" / "export" / "cfr.fbx"
    assert exported.is_file() and export.calls == ["the MetaHuman skeleton"]
    assert window.status_label.text() == f"Exported {exported}"
    assert (detect.calls, solve.calls, skeleton.calls) == (["cam01"], ["cam01"], 1)
    assert has_overlay(window) and has_skeleton(window)
    assert window.open_export_action.isEnabled()


def test_the_animation_of_a_solve_has_126_joints_valid_parents_and_the_take_frame_rate(solved_take):
    animation = load_animation(solved_take)
    assert len(animation.joint_names) == 126 and animation.joint_names[0] != "body_world"
    assert animation.positions.shape == (50, 126, 3)
    assert animation.fps == float(solved_take.frame_rate) == 25.0
    joints = np.arange(126)
    assert np.all((animation.parents >= -1) & (animation.parents < joints))
    children_of_world = np.flatnonzero(mhr.skeleton().parents == 0) - 1
    assert np.array_equal(np.flatnonzero(animation.parents == -1), children_of_world)


def test_a_solve_of_the_wrong_shape_is_reported(solved_take):
    np.savez(solved_take.solve_dir / "body.npz", joint_positions=np.zeros((5, 10, 3), np.float32))
    with pytest.raises(GothaError) as error:
        load_animation(solved_take)
    assert error.value.code == "solve_invalid"


def test_a_damaged_solve_is_reported_when_the_take_opens(window, solved_take, errors):
    (solved_take.solve_dir / "body.json").write_text("{", encoding="utf-8")
    window.open_take(solved_take.folder)
    assert errors == ["solve_invalid"]
    assert window.summary_label.text() == "" and not has_skeleton(window)


def test_take_menu_follows_what_the_take_has(window, saved_take, detect, solve, export):
    def states():
        return tuple(
            action.isEnabled()
            for action in (window.keypoints_action, window.solve_action, window.export_action, window.open_export_action)
        )

    assert states() == (False, False, False, False)
    window.open_take(saved_take.folder)
    assert states() == (True, False, False, False)
    detect(saved_take, None, "cam01", lambda fraction: None)
    window.open_take(saved_take.folder)
    assert states() == (True, True, False, False)
    solve(saved_take, None, "cam01", lambda fraction: None)
    window.open_take(saved_take.folder)
    assert states() == (True, True, True, False)
    export(saved_take, None, lambda fraction: None)
    window.open_take(saved_take.folder)
    assert states() == (True, True, True, True)


def test_stage_actions_are_disabled_while_a_job_runs(qtbot, window, exported_take, solve):
    window.open_take(exported_take.folder)
    solve.release.clear()
    window.solve_action.trigger()
    wait_for_stage(qtbot, window, "Solving")
    assert not window.solve_action.isEnabled() and not window.export_action.isEnabled()
    assert window.open_export_action.isEnabled()
    solve.release.set()
    idle(qtbot, window)
    assert window.solve_action.isEnabled() and window.export_action.isEnabled()


def test_one_stage_can_be_run_again_from_the_menu(qtbot, window, exported_take, solve, skeleton, export):
    window.open_take(exported_take.folder)
    window.solve_action.trigger()
    idle(qtbot, window)
    assert (len(solve.calls), skeleton.calls, len(export.calls)) == (2, 0, 1)  # the first solve was the fixture's
    assert window.summary_label.text().startswith("Solved 50 frames")
    window.export_action.trigger()
    idle(qtbot, window)
    assert (len(solve.calls), skeleton.calls, len(export.calls)) == (2, 1, 2)
    assert window.status_label.text() == f"Exported {exported_take.export_dir / 'saved.fbx'}"


def test_a_solve_that_was_cut_short_is_not_a_solve(window, solved_take):
    (solved_take.solve_dir / "body.json").unlink()  # the solver writes the record last
    window.open_take(solved_take.folder)
    assert window.solve_action.isEnabled() and not window.export_action.isEnabled()
    assert window.summary_label.text() == ""


def test_the_solve_summary_comes_from_the_record(window, solved_take):
    record = {"metrics": {"frames_solved": 1234, "elapsed_seconds": 59.6, "device_memory_used_peak": 8 * 1024**3 + 512 * 1024**2}}
    (solved_take.solve_dir / "body.json").write_text(json.dumps(record), encoding="utf-8")
    window.open_take(solved_take.folder)
    assert window.summary_label.text() == "Solved 1234 frames in 60 s. Peak graphics memory on the card, all programs included: 8.5 GB."
    record["metrics"]["device_memory_used_peak"] = None
    (solved_take.solve_dir / "body.json").write_text(json.dumps(record), encoding="utf-8")
    window.open_take(solved_take.folder)
    assert window.summary_label.text() == "Solved 1234 frames in 60 s."


def test_a_take_opened_later_shows_the_solve_and_nothing_stale_after_another_opens(window, solved_take, saved_take, tmp_path, clips):
    window.open_take(solved_take.folder)
    assert has_overlay(window) and has_skeleton(window) and window.summary_label.text()
    other = Take.create(tmp_path / "other", "other")
    import_video(other, clips["cfr"])
    window.open_take(other.folder)
    assert not has_skeleton(window) and window.summary_label.text() == ""


def test_open_export_folder_opens_the_takes_export_folder(window, exported_take, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", opened.append)
    window.open_take(exported_take.folder)
    window.open_export_action.trigger()
    assert opened == [QUrl.fromLocalFile(str(exported_take.export_dir))]


def test_a_failing_solve_keeps_the_video_and_keypoints_and_shows_the_error(qtbot, window, solve, skeleton, export, clips, errors):
    solve.fail = GothaError("gpu_out_of_memory", "ran out")
    window.import_video(clips["cfr"])
    idle(qtbot, window)
    assert errors == ["gpu_out_of_memory"]
    assert window.status_label.text() == "Failed"
    assert window.slider.maximum() == 49 and has_overlay(window) and not has_skeleton(window)
    assert skeleton.calls == 0 and export.calls == []
    assert window.solve_action.isEnabled() and not window.export_action.isEnabled()


def test_cancelling_during_the_solve_keeps_what_was_done(qtbot, window, solve, skeleton, clips):
    solve.release.clear()
    window.import_video(clips["cfr"])
    wait_for_stage(qtbot, window, "Solving")
    window.cancel_button.click()
    idle(qtbot, window)
    assert window.status_label.text() == "Cancelled"
    assert has_overlay(window) and not has_skeleton(window) and skeleton.calls == 0


class TestLicence:
    def test_declining_leaves_the_take_as_it_was(self, make_window, store, keypointed_take, solve, monkeypatch):
        uninstall_solve_models(store)
        window = make_window(store)
        monkeypatch.setattr(LicenceDialog, "exec", lambda self: LicenceDialog.DialogCode.Rejected)
        window.open_take(keypointed_take.folder)
        window.solve_action.trigger()
        assert not window.busy and solve.calls == []
        assert has_overlay(window) and window.solve_action.isEnabled()

    def test_the_screen_lists_the_solve_models_that_are_missing(self, make_window, store, keypointed_take, monkeypatch):
        uninstall_solve_models(store)
        shown = []
        monkeypatch.setattr(LicenceDialog, "exec", lambda dialog: shown.append([box.model.id for box in dialog.boxes]) or 0)
        window = make_window(store)
        window.open_take(keypointed_take.folder)
        window.solve_action.trigger()
        assert shown == [list(SOLVE_MODELS)]

    def test_the_token_reaches_the_download_and_is_never_saved(
        self, qtbot, make_window, store, server, keypointed_take, solve, monkeypatch, tmp_path
    ):
        uninstall_solve_models(store)
        monkeypatch.setattr(LicenceDialog, "exec", accepting(server.token))
        window = make_window(store)
        window.open_take(keypointed_take.folder)
        window.solve_action.trigger()
        idle(qtbot, window)
        assert all(store.is_installed(model_id) for model_id in SOLVE_MODELS)
        assert solve.calls == ["cam01"]
        QSettings("Gotha", "Gotha").sync()
        saved = [path.read_bytes() for path in tmp_path.rglob("*") if path.is_file() and path.suffix in {".ini", ".json"}]
        assert saved and not any(server.token.encode() in data for data in saved)

    def test_without_a_token_the_pipeline_stops_before_the_solve_and_keeps_the_keypoints(
        self, qtbot, make_window, store, solve, skeleton, clips, errors, monkeypatch, library
    ):
        uninstall_solve_models(store)
        monkeypatch.setattr(LicenceDialog, "exec", accepting())
        window = make_window(store)
        window.import_video(clips["cfr"])
        idle(qtbot, window)
        assert errors == ["model_token_missing"]
        assert has_overlay(window) and window.slider.maximum() == 49 and not has_skeleton(window)
        assert (library / "cfr" / "keypoints2d" / "cam01.npz").is_file()
        assert solve.calls == [] and skeleton.calls == 0
        assert window.solve_action.isEnabled()

    def test_a_refused_token_stops_with_access_denied(self, qtbot, make_window, store, keypointed_take, errors, monkeypatch):
        uninstall_solve_models(store)
        monkeypatch.setattr(LicenceDialog, "exec", accepting("not the token"))
        window = make_window(store)
        window.open_take(keypointed_take.folder)
        window.solve_action.trigger()
        idle(qtbot, window)
        assert errors == ["model_access_denied"]
        assert has_overlay(window) and window.status_label.text() == "Failed"

    def test_a_model_missing_from_the_manifest_starts_nothing(self, make_window, store, clips, errors, library, monkeypatch):
        del store.manifest["sam-3d-body-code"]
        monkeypatch.setattr(LicenceDialog, "exec", lambda dialog: pytest.fail("dialog shown"))
        window = make_window(store)
        window.import_video(clips["cfr"])
        assert errors == ["model_unknown"] and not window.busy
        assert not library.exists() or list(library.iterdir()) == []


def test_the_interface_does_not_import_torch():
    code = "import gotha.ui.main_window, sys; sys.exit('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], env={**os.environ, "QT_QPA_PLATFORM": "offscreen"}, capture_output=True)
    assert result.returncode == 0, result.stderr.decode()


def test_the_new_actions_and_status_follow_a_language_switch(qapp, qtbot, window, clips, library):
    window.import_video(clips["cfr"])
    idle(qtbot, window)
    window.language_actions["ga"].trigger()
    qapp.processEvents()
    assert window.solve_action.text() == "&Réitigh"
    assert window.export_action.text() == "&Easpórtáil FBX"
    assert window.open_export_action.text() == "&Oscail an fillteán easpórtála"
    assert window.summary_label.text() == "Réitíodh 50 fráma i 187 s. Uasmhéid cuimhne grafaicí ar an gcárta, gach clár san áireamh: 5.4 GB."
    assert window.status_label.text() == f"Easpórtáilte: {library / 'cfr' / 'export' / 'cfr.fbx'}"
    assert window.summary_label.accessibleName() == "Achoimre ar an réiteach"


def test_new_controls_have_names_and_room(window):
    assert window.summary_label.accessibleName() == "Solve summary"
    for action in (window.solve_action, window.export_action, window.open_export_action):
        assert action.text() and action in window.take_menu.actions()
    mnemonics = [a.text().split("&")[1][0].lower() for a in window.take_menu.actions() if "&" in a.text()]
    assert len(mnemonics) == len(set(mnemonics))


def test_the_gated_model_box_explains_the_access_link_and_token_field(qtbot, make_store):
    store = make_store(installed=False)
    dialog = LicenceDialog(list(store.manifest.values()))
    qtbot.addWidget(dialog)
    dialog.show()
    plain = [box for box in dialog.boxes if box.model.id != GATED_MODEL]
    gated = next(box for box in dialog.boxes if box.model.id == GATED_MODEL)
    assert all(box.access is None and box.token_field is None for box in plain)
    assert "approve" in gated.access.text() and "days" in gated.access.text()
    assert f'href="{ACCESS_PAGE}"' in gated.access.text()
    field = gated.token_field
    assert field.echoMode() == field.EchoMode.Password
    assert field.accessibleName() == f"Hugging Face access token for {GATED_MODEL}"
    assert field.accessibleDescription() and field.minimumHeight() >= 24
    assert gated.token_label.buddy() is field and "optional" in gated.token_label.text()
    assert dialog.tokens() == {}
    field.setText("  hf_secret ")
    assert dialog.tokens() == {GATED_MODEL: "hf_secret"}


def test_the_access_link_opens_in_the_browser(qtbot, make_store, monkeypatch):
    dialog = LicenceDialog(list(make_store(installed=False).manifest.values()))
    qtbot.addWidget(dialog)
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", opened.append)
    next(box for box in dialog.boxes if box.access).access.linkActivated.emit(ACCESS_PAGE)
    assert opened == [QUrl(ACCESS_PAGE)]


def test_the_gated_box_is_translated(qapp, qtbot, make_store):
    from gotha.ui.i18n import set_language

    dialog = LicenceDialog(list(make_store(installed=False).manifest.values()))
    qtbot.addWidget(dialog)
    set_language(qapp, "ga")
    qapp.processEvents()
    gated = next(box for box in dialog.boxes if box.access)
    assert gated.token_label.text() == "Ceadchomhartha rochtana Hugging Face (roghnach)"
    assert "Iarr rochtain ar Hugging Face" in gated.access.text()
    assert gated.token_field.accessibleName() == f"Ceadchomhartha rochtana Hugging Face do {GATED_MODEL}"
