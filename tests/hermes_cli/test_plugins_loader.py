import contextvars
import threading

import pytest

from hermes_cli import plugins_loader


def test_nested_plugin_load_runs_inline_on_deadline_worker(monkeypatch):
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 0.3)
    abandoned = []

    class Context:
        def __init__(self, name):
            self.name = name

        def _abandon_load(self):
            abandoned.append(self.name)

    observed_threads = []
    rejected = threading.Event()
    release = threading.Event()

    def outer_load():
        observed_threads.append(threading.current_thread())
        plugins_loader.run_with_load_deadline(
            "done", Context("done"), lambda: observed_threads.append(threading.current_thread()),
        )
        try:
            plugins_loader.run_with_load_deadline("hung", Context("hung"), release.wait)
        except plugins_loader.PluginLoadTimeout:
            rejected.set()

    with pytest.raises(plugins_loader.PluginLoadTimeout):
        plugins_loader.run_with_load_deadline("outer", Context("outer"), outer_load)
    release.set()

    assert rejected.wait(5)
    assert len(observed_threads) == 2
    assert observed_threads[0] is observed_threads[1]
    # The outer timeout abandons only contexts still loading, not a nested load that already finished.
    assert abandoned == ["outer", "hung"]


def test_timeout_revokes_worker_identity_and_rejects_late_loads(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 2)
    manager = PluginManager()
    lock = manager._discovery_lock
    release = threading.Event()
    started, observed, late = [], [], []

    def context(name):
        return PluginContext(PluginManifest(name=name, key=name, source="user"), manager)

    def identity():
        return (plugins_loader.in_plugin_load_worker(), plugins_loader.in_plugin_discovery(),
                plugins_loader.plugin_load_parent_holds(lock))

    def worker():
        started.append((threading.current_thread(), contextvars.copy_context(), identity()))
        release.wait(10)
        observed.append(identity())
        try:
            plugins_loader.run_with_load_deadline("late", context("late"), lambda: late.append("worker"))
        except plugins_loader.PluginLoadTimeout:
            observed.append("rejected")

    try:
        with lock, pytest.raises(plugins_loader.PluginLoadTimeout):
            plugins_loader.run_with_load_deadline("outer", context("outer"), worker)
        thread, copied, initial = started[0]
        assert initial == (True, True, True)
        assert copied.run(identity) == (False, False, False)
    finally:
        release.set()
        if started:
            started[0][0].join(5)

    assert not thread.is_alive()
    assert observed == [(False, False, False), "rejected"]
    with pytest.raises(plugins_loader.PluginLoadTimeout):
        copied.run(plugins_loader.run_with_load_deadline, "late", context("late"), lambda: late.append("copy"))
    assert late == []


def test_completed_load_context_can_start_an_independent_load(monkeypatch):
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 5)
    run = plugins_loader.run_with_load_deadline
    copied = run("done", object(), contextvars.copy_context)
    assert not copied.run(plugins_loader.in_plugin_load_worker)
    assert copied.run(run, "next", object(), threading.current_thread) is not threading.current_thread()


@pytest.mark.parametrize("failures", [{"outer"}, {"inner"}, {"outer", "inner"}])
def test_host_notification_failure_preserves_timeout_cleanup(tmp_path, monkeypatch, failures):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 2)
    manager = PluginManager()
    release = threading.Event()
    workers, reports = [], []

    def context(name):
        ctx = PluginContext(PluginManifest(name=name, key=name, source="user"), manager)
        ctx._on_abandon = lambda: notify(name)
        return ctx

    def notify(name):
        # The first host notification can block or fail. All registrars must already be closed.
        reports.append((name, outer._load_abandoned, inner._load_abandoned,
                        workers[0] in plugins_loader._ABANDONED_LOADERS))
        if name in failures:
            raise RuntimeError("host notification unavailable")

    outer, inner = context("outer"), context("inner")

    def nested():
        workers.append(threading.current_thread())
        release.wait(15)

    def load():
        plugins_loader.run_with_load_deadline("inner", inner, nested)

    try:
        with pytest.raises(plugins_loader.PluginLoadTimeout, match="load timed out"):
            plugins_loader.run_with_load_deadline("outer", outer, load)
        assert reports == [("outer", True, True, True), ("inner", True, True, True)]
    finally:
        release.set()
        if workers:
            workers[0].join(5)
