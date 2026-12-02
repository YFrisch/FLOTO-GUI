from floto_gui.services.thread_service import ThreadService


def test_thread_service_runs_function(qtbot):
    service = ThreadService()
    results = []

    started = service.run(lambda value: value * 2, results.append, 21)

    assert started is True

    qtbot.waitUntil(lambda: len(results) > 0, timeout=1000)


def test_clear_resets_references(qtbot):
    service = ThreadService()

    service.thread = object()
    service.worker = object()

    service._clear()

    assert service.thread is None
    assert service.worker is None


def test_thread_service_does_not_start_second_thread(qtbot):
    service = ThreadService()
    results = []

    def slow_task():
        import time

        time.sleep(0.2)
        return "done"

    first_started = service.run(
        slow_task,
        results.append,
    )

    second_started = service.run(
        slow_task,
        results.append,
    )

    assert first_started is True
    assert second_started is False

    qtbot.waitUntil(
        lambda: results == ["done"],
        timeout=2000,
    )
