import pytest
from PySide6.QtCore import QThread

from gotha.errors import GothaError
from gotha.ui.jobs import Job, Stage


@pytest.fixture
def events():
    return []


def run_job(qtbot, stages, events):
    job = Job(stages)
    gui = QThread.currentThread()

    def note(*event):
        events.append((QThread.currentThread() is gui, *event))

    job.stage_started.connect(lambda name: note("started", name))
    job.progress.connect(lambda fraction: note("progress", fraction))
    job.finished.connect(lambda: note("finished"))
    job.failed.connect(lambda code, message: note("failed", code, message))
    job.cancelled.connect(lambda: note("cancelled"))
    job.start()
    qtbot.waitUntil(lambda: any(e[1] in ("finished", "failed", "cancelled") for e in events), timeout=5000)
    job.wait()
    return job


def test_stages_run_in_order_and_signals_arrive_on_the_gui_thread(qtbot, events):
    order = []

    def stage(label):
        def run(progress):
            order.append(label)
            progress(0.25)
            progress(1.0)

        return run

    stages = [
        Stage("one", stage("one"), lambda: events.append((True, "done", "one"))),
        Stage("two", stage("two")),
    ]
    run_job(qtbot, stages, events)
    assert order == ["one", "two"]
    assert all(on_gui for on_gui, *_ in events)
    assert [e[1:] for e in events] == [
        ("started", "one"), ("progress", 0.25), ("progress", 1.0), ("done", "one"),
        ("started", "two"), ("progress", 0.25), ("progress", 1.0), ("finished",),
    ]


def test_a_gotha_error_reports_its_code_and_stops_later_stages(qtbot, events):
    ran = []

    def fail(progress):
        raise GothaError("probe_failed", "cannot read it")

    run_job(qtbot, [Stage("a", fail), Stage("b", lambda progress: ran.append("b"))], events)
    assert events[-1] == (True, "failed", "probe_failed", "cannot read it")
    assert ran == []


def test_any_other_exception_is_reported_as_unexpected(qtbot, events):
    def fail(progress):
        raise ZeroDivisionError("division by zero")

    run_job(qtbot, [Stage("a", fail)], events)
    assert events[-1] == (True, "failed", "unexpected", "division by zero")


def test_cancel_stops_the_stage_at_its_next_progress_tick(qtbot, events):
    reached = []

    def stage(progress):
        progress(0.1)
        while True:
            reached.append(1)
            progress(0.5)
            QThread.msleep(5)

    job = Job([Stage("a", stage), Stage("b", lambda progress: reached.append("b"))])
    job.cancelled.connect(lambda: events.append("cancelled"))
    job.start()
    qtbot.waitUntil(lambda: len(reached) > 2, timeout=5000)
    job.cancel()
    qtbot.waitUntil(lambda: events == ["cancelled"], timeout=5000)
    job.wait()
    assert not job.running
    assert "b" not in reached
