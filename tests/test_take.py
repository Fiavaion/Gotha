import json

import pytest

from gotha.errors import GothaError
from gotha.take import Camera, Take


def test_create_makes_layout_and_take_json(tmp_path):
    take = Take.create(tmp_path / "t", "first")
    for sub in (take.video_dir, take.keypoints2d_dir, take.solve_dir, take.export_dir):
        assert sub.is_dir()
    data = json.loads((tmp_path / "t" / "take.json").read_text(encoding="utf-8"))
    assert data["format_version"] == 1
    assert data["name"] == "first"
    assert data["frame_rate"] is None
    assert data["slate"] == ""
    assert data["cameras"] == []
    assert data["created"].endswith("+00:00")


def test_create_refuses_existing_take(tmp_path):
    Take.create(tmp_path, "a")
    with pytest.raises(GothaError) as error:
        Take.create(tmp_path, "b")
    assert error.value.code == "take_exists"


def test_open_missing_take(tmp_path):
    with pytest.raises(GothaError) as error:
        Take.open(tmp_path)
    assert error.value.code == "take_not_found"


def test_open_unknown_version(tmp_path):
    take = Take.create(tmp_path, "a")
    path = tmp_path / "take.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "format_version": 2}))
    with pytest.raises(GothaError) as error:
        Take.open(take.folder)
    assert error.value.code == "take_version_unsupported"


def test_open_malformed_take(tmp_path):
    (tmp_path / "take.json").write_text("{not json")
    with pytest.raises(GothaError) as error:
        Take.open(tmp_path)
    assert error.value.code == "take_invalid"


def test_round_trip_and_next_camera_id(tmp_path):
    from fractions import Fraction

    take = Take.create(tmp_path, "a")
    take.frame_rate = Fraction(30000, 1001)
    take.slate = "scene 1"
    take.cameras.append(Camera("cam01", "video/cam01.source.mp4", "video/cam01.mp4", "x.mp4", "ab", {"codec": "h264"}, 4, 2, 9))
    take.save()
    reopened = Take.open(tmp_path)
    assert reopened.frame_rate == Fraction(30000, 1001)
    assert reopened.slate == "scene 1"
    assert reopened.cameras == take.cameras
    assert reopened.next_camera_id() == "cam02"
    assert not (tmp_path / "take.json.tmp").exists()
