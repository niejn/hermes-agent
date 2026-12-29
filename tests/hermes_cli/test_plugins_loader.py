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


def test_mixed_load_defers_reentry_until_the_middle_manager_can_run(tmp_path, monkeypatch):
    from agent.memory_provider import spawn_context_thread
    from gateway.platform_registry import PlatformRegistry
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 10)
    registry = PlatformRegistry()
    calls, results = [], []

    def context(name):
        manager = PluginManager(scope_key=str(tmp_path / name))
        return PluginContext(PluginManifest(name=name, key=name, source="user"), manager)

    outer, middle, child = (context(name) for name in ("outer", "middle", "child"))
    middle_lock = middle._manager._discovery_lock

    def deferred():
        calls.append(threading.current_thread())

    deferred.runs_under = middle_lock
    registry.register_deferred("adapter", deferred)

    def load(ctx, fn):
        with ctx._manager._discovery_lock:
            return plugins_loader.run_with_load_deadline(ctx.plugin_id, ctx, fn)

    def nested():
        # The child cannot take the middle lock while its owner waits for this thread.
        thread = spawn_context_thread(lambda: results.append(load(child, lambda: registry.get("adapter"))),
                                      name="child-discovery")
        thread.start()
        thread.join(3)
        assert not thread.is_alive(), "child waited for the synchronous middle load"
        assert results == [None] and not calls
        # The middle load itself can re-enter its own lock and finish the pending work.
        registry.get("adapter")
        assert calls == [threading.current_thread()]

    load(outer, lambda: load(middle, nested))


@pytest.mark.parametrize("value, expected", [
    (float("nan"), 10), ("NaN", 10), ("invalid", 10), (-1, 10),
    (float("-inf"), 10), (float("inf"), 600), (0, 0), (2.5, 2.5),
])
def test_plugin_timeout_is_valid_before_starting_a_worker(monkeypatch, value, expected):
    from hermes_cli import config

    monkeypatch.setattr(config, "load_config_readonly", lambda: {"plugins": {"load_timeout_seconds": value}})
    assert plugins_loader._resolve_plugin_load_timeout() == expected


def test_interrupted_join_blocks_late_registration(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 10)
    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="late", key="late", source="user"), manager)
    release, entered = threading.Event(), threading.Event()
    workers = []
    join = threading.Thread.join

    def register():
        workers.append(threading.current_thread())
        entered.set()
        release.wait(15)
        ctx.register_hook("post_tool_call", lambda **kw: None)

    def interrupted(thread, timeout=None):
        if entered.wait(5) and thread is workers[0]:
            raise InterruptedError("wait interrupted")
        return join(thread, timeout)

    try:
        with monkeypatch.context() as patch, pytest.raises(InterruptedError, match="wait interrupted"):
            patch.setattr(threading.Thread, "join", interrupted)
            plugins_loader.run_with_load_deadline("late", ctx, register)
    finally:
        release.set()
        if workers:
            workers[0].join(5)
    assert workers and not workers[0].is_alive()
    assert not manager._hooks.get("post_tool_call")


def test_deadline_capacity_reserves_before_start_and_reclaims_after_exit(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_loader, "_MAX_ABANDONED_LOADERS", 2)
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 2)
    manager = PluginManager()
    run = plugins_loader.run_with_load_deadline
    entered = threading.Barrier(3)
    release = threading.Event()
    workers, errors = [], []

    def context(name):
        return PluginContext(PluginManifest(name=name, key=name, source="user"), manager)

    def block():
        workers.append(threading.current_thread())
        entered.wait(8)
        release.wait(20)

    def submit(name):
        try:
            run(name, context(name), lambda: run("nested", context("nested"), block))
        except plugins_loader.PluginLoadTimeout as exc:
            errors.append(str(exc))

    callers = [threading.Thread(target=submit, args=(name,), daemon=True) for name in ("a", "b")]
    try:
        for caller in callers:
            caller.start()
        entered.wait(8)  # Both workers run together and synchronous nesting needs no third slot.
        with pytest.raises(plugins_loader.PluginLoadTimeout, match="slots occupied"):
            run("overflow", context("overflow"), lambda: pytest.fail("started above capacity"))
        for caller in callers:
            caller.join(8)
        assert len(errors) == 2 and all("load timed out" in error for error in errors)
        with pytest.raises(plugins_loader.PluginLoadTimeout, match="2 timed out"):
            run("late", context("late"), lambda: pytest.fail("reused a live abandoned slot"))
    finally:
        release.set()
        for thread in callers + workers:
            thread.join(5)
    assert run("recovered", context("recovered"), lambda: "ok") == "ok"


def test_deadline_capacity_recovers_from_start_and_plugin_errors(monkeypatch):
    run = plugins_loader.run_with_load_deadline
    monkeypatch.setattr(plugins_loader, "_MAX_ABANDONED_LOADERS", 1)
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 5)

    original_start = threading.Thread.start
    pending = []
    executed = threading.Event()

    def fail_start(thread):
        pending.append(thread)
        patch.setattr(threading.Thread, "start", original_start)
        with pytest.raises(plugins_loader.PluginLoadTimeout, match="1 loading, 0 timed out"):
            run("concurrent", object(), lambda: pytest.fail("lost a pending reservation"))
        raise RuntimeError("cannot start worker")

    def fail_plugin():
        raise ValueError("plugin failed")

    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="cannot start worker"):
        patch.setattr(threading.Thread, "start", fail_start)
        run("start", object(), executed.set)
    # Simulate a native thread reaching its target after start() was interrupted.
    pending[0].start()
    pending[0].join(5)
    assert not pending[0].is_alive() and not executed.is_set()
    with pytest.raises(ValueError, match="plugin failed"):
        run("plugin", object(), fail_plugin)
    assert run("recovered", object(), lambda: "ok") == "ok"
