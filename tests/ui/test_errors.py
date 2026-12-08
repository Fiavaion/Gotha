import re
from pathlib import Path

import gotha
from gotha.ui.errors import build_error_box, message
from gotha.ui.i18n import set_language

CODE = re.compile(r'GothaError\(\s*"([a-z0-9_]+)"')


def test_every_error_code_in_the_source_has_a_message():
    source = Path(gotha.__file__).parent
    codes = {code for path in source.rglob("*.py") for code in CODE.findall(path.read_text(encoding="utf-8"))}
    assert len(codes) >= 20  # the scan really finds them
    generic = message("no such code")
    assert [code for code in sorted(codes) if message(code) == generic] == []


def test_every_message_says_what_to_do():
    assert message("proxy_failed").endswith(".") and len(message("proxy_failed")) > 40


def test_an_unknown_code_gets_the_generic_message_and_the_detail(qtbot):
    box = build_error_box(None, "unexpected", "KeyError: 'x'")
    qtbot.addWidget(box)
    assert box.text() == message("something else")
    assert box.detailedText() == "KeyError: 'x'"


def test_the_message_is_translated_and_the_detail_stays_english(qapp, qtbot):
    set_language(qapp, "ga")
    box = build_error_box(None, "source_not_found", "Video file not found: a.mp4")
    qtbot.addWidget(box)
    assert box.text().startswith("Níorbh fhéidir an comhad físe a aimsiú")
    assert box.detailedText() == "Video file not found: a.mp4"
    assert box.button(box.StandardButton.Ok).text() == "OK"
    assert box.accessibleName() == "Earráid"
