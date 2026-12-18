"""CPU-only unit tests for native ContextPilot eviction sync in SGLang."""

from __future__ import annotations

import importlib.util
import json
import os
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

_LOCALHOST = "127.0.0.1"
_TEST_INDEX_URL = f"http://{_LOCALHOST}:8765"

try:
    from sglang.srt.mem_cache.contextpilot_sync import (
        ENV_CONTEXTPILOT_INDEX_URL,
        ContextPilotEvictionSync,
    )
    from sglang.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:
    # Allow running directly in lightweight Python environments without full sglang deps.
    _sync_path = (
        Path(__file__).resolve().parents[4]
        / "python"
        / "sglang"
        / "srt"
        / "mem_cache"
        / "contextpilot_sync.py"
    )
    _spec = importlib.util.spec_from_file_location("contextpilot_sync", _sync_path)
    _mod = importlib.util.module_from_spec(_spec)
    assert _spec.loader is not None
    _spec.loader.exec_module(_mod)
    ENV_CONTEXTPILOT_INDEX_URL = _mod.ENV_CONTEXTPILOT_INDEX_URL
    ContextPilotEvictionSync = _mod.ContextPilotEvictionSync

try:
    import torch  # noqa: F401
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixCache
    from sglang.srt.mem_cache.unified_cache.components import ComponentType
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        DemoteResult,
        DropSubtreeNoHostResult,
        EvictDeviceLeafResult,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.test.tree_slots import index_slots

    _HAS_SGLANG_DEPS = True
except Exception:
    _HAS_SGLANG_DEPS = False


class TestContextPilotEvictionSync(unittest.TestCase):
    def test_disabled_when_url_unset_or_non_primary_rank(self):
        with patch.dict(os.environ, {}, clear=True):
            sync = ContextPilotEvictionSync()
            self.assertFalse(sync.enabled)
            sync.record_request("req-1", 10)
            self.assertEqual(sync.get_tracked_request_ids(), set())

        non_primary = ContextPilotEvictionSync(
            index_url=_TEST_INDEX_URL,
            is_primary_rank=False,
        )
        self.assertFalse(non_primary.enabled)
        non_primary.record_request("req-1", 10)
        self.assertEqual(non_primary.get_tracked_request_ids(), set())

    def test_reads_env_var_and_strips_trailing_slash(self):
        with patch.dict(
            os.environ,
            {ENV_CONTEXTPILOT_INDEX_URL: _TEST_INDEX_URL + "/"},
            clear=False,
        ):
            sync = ContextPilotEvictionSync()
            self.assertTrue(sync.enabled)
            self.assertEqual(sync.index_url, _TEST_INDEX_URL)

    def test_filters_health_check_and_rebinds_across_checkpoints(self):
        sent: list[tuple[str, list[str]]] = []
        sync = ContextPilotEvictionSync(
            index_url=_TEST_INDEX_URL,
            sender=lambda url, rids: sent.append((url, rids)),
            async_dispatch=False,
        )

        sync.record_request("HEALTH_CHECK_001", 1)
        self.assertEqual(sync.get_tracked_request_ids(), set())

        # Request checkpoints at node 10, then advances to node 20.
        sync.record_request("req-1", 10)
        sync.record_request("req-1", 20)
        sync.record_request("req-2", 20)
        self.assertEqual(sync.get_request_node("req-1"), 20)
        self.assertTrue(sync.is_request_in_cache("req-1"))

        # Evicting the old node 10 must not report req-1.
        sync.begin_evict()
        sync.on_node_evicted(10)
        self.assertEqual(sync.end_evict(), [])
        self.assertEqual(sent, [])

        # Evicting node 20 reports both req-1 and req-2 in one batch.
        sync.begin_evict()
        sync.on_node_evicted(20)
        evicted = sync.end_evict()
        self.assertEqual(set(evicted), {"req-1", "req-2"})
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0][0], _TEST_INDEX_URL)
        self.assertEqual(set(sent[0][1]), {"req-1", "req-2"})
        self.assertEqual(sync.get_tracked_request_ids(), set())

    def test_reset_clears_state(self):
        sync = ContextPilotEvictionSync(
            index_url=_TEST_INDEX_URL,
            async_dispatch=False,
        )
        sync.record_request("req-a", 100)
        self.assertTrue(sync.is_request_in_cache("req-a"))
        sync.reset()
        self.assertFalse(sync.is_request_in_cache("req-a"))
        self.assertEqual(sync.get_tracked_request_ids(), set())

    def test_custom_callback(self):
        received: list[set[str]] = []
        sync = ContextPilotEvictionSync(index_url="", is_primary_rank=True)
        sync.set_eviction_callback(received.append)
        self.assertTrue(sync.enabled)

        sync.record_request("req-cb", 7)
        sync.begin_evict()
        sync.on_node_evicted(7)
        sync.end_evict()
        self.assertEqual(received, [{"req-cb"}])

    def test_async_http_post_evict_end_to_end(self):
        captured: list[tuple[str, str, str, dict, float]] = []
        got_req = threading.Event()

        class _FakeResp:
            def read(self):
                return b'{"status":"ok"}'

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=None):
            captured.append(
                (
                    req.full_url,
                    req.get_method(),
                    req.get_header("Content-type"),
                    json.loads(req.data.decode("utf-8")),
                    timeout,
                )
            )
            got_req.set()
            return _FakeResp()

        sync = ContextPilotEvictionSync(
            index_url=_TEST_INDEX_URL,
            async_dispatch=True,
            timeout=2.0,
        )
        try:
            with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                sync.record_request("req-http-1", 42)
                sync.record_request("req-http-2", 43)
                sync.begin_evict()
                sync.on_node_evicted(42)
                sync.on_node_evicted(43)
                sync.end_evict()

                self.assertTrue(got_req.wait(timeout=3.0))
                sync.flush(timeout=3.0)

            self.assertEqual(len(captured), 1)
            url, method, content_type, payload, timeout = captured[0]
            self.assertEqual(url, f"{_TEST_INDEX_URL}/evict")
            self.assertEqual(method, "POST")
            self.assertEqual(content_type, "application/json")
            self.assertEqual(
                set(payload["request_ids"]),
                {"req-http-1", "req-http-2"},
            )
            self.assertEqual(timeout, 2.0)
        finally:
            sync.close()

    def test_unreachable_server_does_not_raise(self):
        sync = ContextPilotEvictionSync(
            index_url=f"http://{_LOCALHOST}:1",
            async_dispatch=False,
            timeout=0.1,
        )
        sync.record_request("req-fail", 99)
        sync.begin_evict()
        sync.on_node_evicted(99)
        # Must swallow network errors without disrupting cache eviction.
        evicted = sync.end_evict()
        self.assertEqual(evicted, ["req-fail"])


@unittest.skipUnless(_HAS_SGLANG_DEPS, "Requires full SGLang dependencies (torch, etc.)")
class TestUnifiedRadixCacheContextPilotIntegration(unittest.TestCase):
    @staticmethod
    def _build_minimal_unified_cache(
        sync: ContextPilotEvictionSync,
    ) -> UnifiedRadixCache:
        cache = object.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.is_write_back = False
        cache.tree_components = (ComponentType.FULL,)
        index_slots(cache, cache.tree_components)
        cache.is_swa_enabled = False
        cache.evicts_by_joint_lru = False
        cache.cache_controller = None
        cache.metrics_collector = None
        cache.contextpilot_sync = sync
        cache.tree_core = MagicMock()
        cache.token_to_kv_pool_allocator = MagicMock()
        cache._tracks_write_through_unbacked_evictions = MagicMock(return_value=False)
        cache._apply_eviction_result = MagicMock()
        cache._record_dropped_tokens = MagicMock()
        return cache

    def test_direct_and_deferred_eviction_hooks(self):
        sent: list[list[str]] = []
        sync = ContextPilotEvictionSync(
            index_url=_TEST_INDEX_URL,
            sender=lambda _url, rids: sent.append(rids),
            async_dispatch=False,
        )
        cache = self._build_minimal_unified_cache(sync)
        sync.record_request("req-direct", 101)
        sync.record_request("req-demote", 102)
        sync.record_request("req-drop", 103)

        # 1) Direct eviction (backup_kv=None) notifies immediately inside _evict.
        cache.tree_core.evict_device_leaf.return_value = EvictDeviceLeafResult(
            backup_kv=None
        )
        tracker = {ComponentType.FULL: 0}
        sync.begin_evict()
        cache._evict_device_leaf(101, tracker)
        self.assertEqual(sync.end_evict(), ["req-direct"])

        # 2) Deferred write-back (backup_kv!=None) does NOT notify until _demote.
        cache.tree_core.evict_device_leaf.return_value = EvictDeviceLeafResult(
            backup_kv=object()
        )
        sync.begin_evict()
        cache._evict_device_leaf(102, tracker)
        self.assertEqual(sync.end_evict(), [])
        self.assertTrue(sync.is_request_in_cache("req-demote"))

        cache.tree_core.demote.return_value = DemoteResult()
        sync.begin_evict()
        cache._demote(102, tracker)
        self.assertEqual(sync.end_evict(), ["req-demote"])

        # 3) Write-back fallback drop notifies only when is_dropped=True.
        cache.tree_core.drop_subtree_no_host.return_value = DropSubtreeNoHostResult(
            is_dropped=True
        )
        sync.begin_evict()
        cache._drop_subtree_no_host(103, tracker)
        self.assertEqual(sync.end_evict(), ["req-drop"])

        self.assertEqual(sent, [["req-direct"], ["req-demote"], ["req-drop"]])

    def test_legacy_radix_cache_native_flag_and_rank_gating(self):
        self.assertTrue(getattr(RadixCache, "_contextpilot_patched", False))

        params_rank0 = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            page_size=1,
            tp_rank=0,
            pp_rank=0,
            contextpilot_index_url=_TEST_INDEX_URL,
        )
        cache0 = RadixCache(params_rank0)
        self.assertTrue(cache0.contextpilot_sync.enabled)

        params_rank1 = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            page_size=1,
            tp_rank=1,
            pp_rank=0,
            contextpilot_index_url=_TEST_INDEX_URL,
        )
        cache1 = RadixCache(params_rank1)
        self.assertFalse(cache1.contextpilot_sync.enabled)


if __name__ == "__main__":
    unittest.main()
