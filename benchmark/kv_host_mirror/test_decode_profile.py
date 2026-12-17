import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_REPO_PYTHON = Path(__file__).resolve().parents[2] / "python"
if _REPO_PYTHON.is_dir() and str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

_PROBE_SPEC = importlib.util.spec_from_file_location(
    "kv_host_mirror_probe_decode_profile", Path(__file__).with_name("probe.py")
)
probe = importlib.util.module_from_spec(_PROBE_SPEC)
_PROBE_SPEC.loader.exec_module(probe)


def test_profile_arm_requires_paired_flag_and_exact_name():
    assert probe._paired_request_context(
        "profile/kv-probe-0", paired=True, profile_env="1"
    ) == ("profile", True)
    for profile_env in (None, "", "0", "true"):
        with pytest.raises(RuntimeError, match="invalid paired replay request"):
            probe._paired_request_context(
                "profile/kv-probe-0", paired=True, profile_env=profile_env
            )
    # Paired requests without the profile flag remain unchanged.
    for arm in ("warmup", "a1", "b1", "b2", "a2"):
        assert probe._paired_request_context(
            f"{arm}/kv-probe-0", paired=True, profile_env=None
        ) == (arm, False)
        assert probe._paired_request_context(
            f"{arm}/kv-probe-0", paired=True, profile_env="1"
        ) == (arm, False)
    # The profile flag alone cannot activate anything outside --paired.
    assert probe._paired_request_context(
        "profile/kv-probe-0", paired=False, profile_env="1"
    ) == (None, False)
    assert probe._paired_request_context(
        "kv-probe-0", paired=False, profile_env="1"
    ) == (None, False)
    for bad in (
        "profile",
        "profile-0/kv-probe-0",
        "PROFILE/kv-probe-0",
        "/kv-probe-0",
        "p/kv-probe-0",
    ):
        with pytest.raises(RuntimeError, match="invalid paired replay request"):
            probe._paired_request_context(bad, paired=True, profile_env="1")


def test_profile_timers_accumulate_and_reset_each_step():
    timers = probe._ProfileTimers()
    timers.set_plan(2_000_000)
    timers.add_early(3_000_000)
    timers.add_publish(5_000_000)
    timers.add_enqueue(4_000_000)
    timers.add_fused(1_000_000)
    timers.add_end(6_000_000)
    timers.add_publish(1_000_000)
    timers.add_end(500_000)
    record = probe._profile_record(
        timers,
        setup_ms=4.0,
        finish_ns=1_500_000,
        ready_to_copy_max_ms=2.5,
    )
    profile = record["profile_ms"]
    assert set(profile) == set(probe._PROFILE_MS_KEYS) | set(probe._PROFILE_COUNT_KEYS)
    assert set(record) == {"profile_ms"}
    assert profile["plan"] == pytest.approx(2.0)
    assert profile["owner"] == pytest.approx(2.0)
    assert profile["early"] == pytest.approx(3.0)
    assert profile["publish"] == pytest.approx(6.0)
    assert profile["end"] == pytest.approx(6.5)
    assert profile["enqueue"] == pytest.approx(4.0)
    assert profile["fused"] == pytest.approx(1.0)
    assert profile["finish"] == pytest.approx(1.5)
    assert profile["ready_to_copy_max"] == pytest.approx(2.5)
    assert profile["publish_count"] == 2
    assert profile["end_count"] == 2
    assert profile["early_count"] == 1
    assert profile["fused_count"] == 1
    for key in probe._PROFILE_MS_KEYS:
        value = profile[key]
        assert isinstance(value, float)
        assert math.isfinite(value) and value >= 0
    for key in probe._PROFILE_COUNT_KEYS:
        assert type(profile[key]) is int

    timers.reset()
    reset = probe._profile_record(
        timers, setup_ms=0.0, finish_ns=0, ready_to_copy_max_ms=0.0
    )
    reset_profile = reset["profile_ms"]
    assert {key: reset_profile[key] for key in probe._PROFILE_MS_KEYS} == {
        key: 0.0 for key in probe._PROFILE_MS_KEYS
    }
    for key in probe._PROFILE_COUNT_KEYS:
        assert reset_profile[key] == 0


def test_profile_ms_values_are_clamped_nonnegative():
    timers = probe._ProfileTimers()
    timers.set_plan(5_000_000)
    timers.add_publish(-10)
    timers.add_end(-1)
    record = probe._profile_record(
        timers,
        setup_ms=1.0,
        finish_ns=-5,
        ready_to_copy_max_ms=0.0,
    )
    profile = record["profile_ms"]
    assert profile["plan"] == pytest.approx(5.0)
    assert profile["owner"] == 0.0
    assert profile["publish"] == 0.0
    assert profile["end"] == 0.0
    assert profile["finish"] == 0.0
    assert profile["ready_to_copy_max"] == 0.0
    assert profile["publish_count"] == 1
    assert profile["end_count"] == 1
    for key in probe._PROFILE_MS_KEYS:
        assert profile[key] >= 0 and math.isfinite(profile[key])


def test_prebound_fused_wrapper_times_real_callable_and_keeps_tensors():
    timers = probe._ProfileTimers()
    calls = []
    sentinel = object()
    tensor = object()

    def prepared():
        calls.append("called")
        return sentinel

    original = {0: (prepared, (tensor,))}
    wrapped = probe._wrap_prebound_fused(original, timers)
    assert wrapped is not original
    assert set(wrapped) == {0}
    timed, record_tensors = wrapped[0]
    assert timed is not prepared
    assert record_tensors == (tensor,)
    assert original[0][0] is prepared
    assert timed() is sentinel
    assert timed() is sentinel
    assert calls == ["called", "called"]
    assert timers.fused_count == 2
    assert timers.fused_ns >= 0
    assert probe._wrap_prebound_fused({}, timers) == {}


def test_profile_pool_nested_timing_and_reset(monkeypatch):
    clock = iter([0, 10, 20, 30, 40, 50])
    monkeypatch.setattr(
        probe,
        "time",
        SimpleNamespace(perf_counter_ns=lambda: next(clock)),
    )
    pool = object.__new__(probe._ProfileKVHostPool)
    pool._profile = probe._ProfileTimers()
    calls = []

    def base_publish(self, layer):
        calls.append(("publish", layer))
        self._enqueue_copy(layer, ("k", "v"))

    def base_enqueue(self, layer, components):
        calls.append(("enqueue", layer, components))
        pool._prebound_fused_kv[layer][0]()

    def base_begin_step(self, plan, bindings=None):
        calls.append(("begin", plan))

    monkeypatch.setattr(probe.AsyncKVHostPool, "publish", base_publish)
    monkeypatch.setattr(probe.AsyncKVHostPool, "_enqueue_copy", base_enqueue)
    monkeypatch.setattr(probe.AsyncKVHostPool, "begin_step", base_begin_step)

    def prepared():
        calls.append("fused")

    pool._prebound_fused_kv = probe._wrap_prebound_fused(
        {0: (prepared, (object(),))}, pool._profile
    )
    pool.publish(0)
    assert calls == [("publish", 0), ("enqueue", 0, ("k", "v")), "fused"]
    profile = probe._profile_record(
        pool._profile, setup_ms=0.0, finish_ns=0, ready_to_copy_max_ms=0.0
    )["profile_ms"]
    assert profile["publish"] == pytest.approx(50 / 1e6)
    assert profile["enqueue"] == pytest.approx(30 / 1e6)
    assert profile["fused"] == pytest.approx(10 / 1e6)
    assert pool._profile.publish_count == 1
    assert pool._profile.fused_count == 1

    pool._profile.add_end(123)
    calls.clear()
    pool.begin_step({"0": {}})
    assert calls == [("begin", {"0": {}})]
    assert pool._profile.publish_ns == 0
    assert pool._profile.end_ns == 0
    assert pool._profile.fused_ns == 0
    assert pool._profile.publish_count == 0
    assert pool._profile.end_count == 0
    assert pool._profile.early_count == 0
    assert pool._profile.fused_count == 0


def test_ensure_mirror_selects_profile_subclass_only_for_profile(monkeypatch):
    created = []

    class FakeBase:
        def __init__(self, plan, *, req_pool_idx=0):
            created.append(("base", plan, req_pool_idx))

    class FakeProfile:
        def __init__(self, plan, *, req_pool_idx=0):
            created.append(("profile", plan, req_pool_idx))

    monkeypatch.setattr(probe, "AsyncKVHostPool", FakeBase)
    monkeypatch.setattr(probe, "_ProfileKVHostPool", FakeProfile)
    plan = {"0": {}}

    state = probe._RunnerState()
    pool = SimpleNamespace()
    mirror = probe._ensure_mirror(state, "kv-probe-0", 0, 1, pool, plan)
    assert isinstance(mirror, FakeBase)
    assert created == [("base", plan, 0)]

    state = probe._RunnerState()
    pool = SimpleNamespace()
    mirror = probe._ensure_mirror(
        state, "profile/kv-probe-0", 0, 1, pool, plan, profile=True
    )
    assert isinstance(mirror, FakeProfile)
    assert created[-1] == ("profile", plan, 0)


def test_profile_rejects_nonfinite_cuda_timing():
    with pytest.raises(RuntimeError, match="invalid profile timing"):
        probe._profile_record(
            probe._ProfileTimers(),
            setup_ms=1.0,
            finish_ns=1,
            ready_to_copy_max_ms=float("nan"),
        )
