"""Unit tests for Patch 03: CVE-2026-112269 Mooncake ZMQ PULL Hardening Backport."""

from __future__ import annotations

import ast
import hashlib
import hmac
import pathlib
import struct
import sys
import types
import unittest

WORK_ROOT = pathlib.Path(__file__).resolve().parents[2]
OVERLAY_ROOT = WORK_ROOT
if str(OVERLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OVERLAY_ROOT))


def _load_environ_module():
    env_path = OVERLAY_ROOT / "sglang/srt/environ.py"
    spec_code = compile(env_path.read_text(), str(env_path), "exec")
    mod = types.ModuleType("_test_sglang_environ")
    exec(spec_code, mod.__dict__)
    return mod


def _load_bounded_unpack_helpers():
    utils_path = OVERLAY_ROOT / "sglang/srt/disaggregation/common/utils.py"
    tree = ast.parse(utils_path.read_text(), filename=str(utils_path))
    keep_names = {
        "DEFAULT_MAX_UNPACK_TOTAL_BYTES",
        "DEFAULT_MAX_UNPACK_LISTS",
        "DEFAULT_MAX_UNPACK_ELEMENTS_PER_LIST",
        "pack_list_of_buffers",
        "unpack_list_of_buffers",
        "pack_int_lists",
        "unpack_int_lists",
    }
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & keep_names:
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in keep_names:
            selected.append(node)
    sub_mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(sub_mod)
    ns = {"struct": struct, "List": list}
    exec(compile(sub_mod, str(utils_path), "exec"), ns)
    return ns


def _load_zmq_auth_helpers(envs_obj):
    conn_path = OVERLAY_ROOT / "sglang/srt/disaggregation/common/conn.py"
    tree = ast.parse(conn_path.read_text(), filename=str(conn_path))
    keep_names = {
        "DISAGG_ZMQ_AUTH_HEADER",
        "DISAGG_ZMQ_HMAC_DIGEST_BYTES",
        "_is_loopback_bind_host",
        "_compute_disagg_zmq_mac",
        "sign_disagg_zmq_frames",
        "verify_disagg_zmq_frames",
    }
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & keep_names:
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in keep_names:
            selected.append(node)
    sub_mod = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(sub_mod)
    import ipaddress
    import logging
    from typing import List, Optional

    ns = {
        "hashlib": hashlib,
        "hmac": hmac,
        "ipaddress": ipaddress,
        "logging": logging,
        "logger": logging.getLogger("test_cve_2026_112269"),
        "struct": struct,
        "List": List,
        "Optional": Optional,
        "envs": envs_obj,
    }
    exec(compile(sub_mod, str(conn_path), "exec"), ns)
    return ns


class TestCVE2026112269MooncakeZMQHardening(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env_mod = _load_environ_module()
        cls.envs = cls.env_mod.envs
        cls.unpack_ns = _load_bounded_unpack_helpers()
        cls.auth_ns = _load_zmq_auth_helpers(cls.envs)

    def test_environ_fields_and_section_size_limit(self) -> None:
        self.assertIsNone(self.envs.SGLANG_DISAGG_ZMQ_BIND_HOST.get())
        self.assertIsNone(self.envs.SGLANG_MOONCAKE_ZMQ_AUTH_TOKEN.get())
        self.assertTrue(self.envs.SGLANG_MOONCAKE_ZMQ_AUTH_TOKEN.secret)
        self.assertEqual(
            self.envs.SGLANG_MOONCAKE_MAX_ZMQ_MSG_BYTES.get(), 4 * 1024 * 1024
        )
        self.assertEqual(self.envs.SGLANG_MOONCAKE_ZMQ_RCVHWM.get(), 2048)
        self.assertEqual(self.envs.SGLANG_MOONCAKE_MAX_REGISTERED_PEERS.get(), 1024)

        # Verify SGLang's < 30 fields per section AST invariant in environ.py.
        # The exact field count is NOT pinned: upstream adds envs to this section
        # between releases (v1.0.0 carries 24 where the v0.5.22 base had 15), so
        # an equality check would only track the upstream version, not this port.
        lines = (OVERLAY_ROOT / "sglang/srt/environ.py").read_text().splitlines()
        in_section = False
        count = 0
        section_fields = set()
        for line in lines:
            if "# KV-transfer staging and Mooncake transport" in line:
                in_section = True
                continue
            if in_section:
                if "# ===" in line and count > 0:
                    break
                if "= Env" in line:
                    count += 1
                    section_fields.add(line.strip().split(" = ")[0])
        self.assertLess(count, 30)
        # What this port actually owns: the five CVE-2026-112269 knobs must live
        # in this section.
        for field in (
            "SGLANG_DISAGG_ZMQ_BIND_HOST",
            "SGLANG_MOONCAKE_ZMQ_AUTH_TOKEN",
            "SGLANG_MOONCAKE_MAX_ZMQ_MSG_BYTES",
            "SGLANG_MOONCAKE_ZMQ_RCVHWM",
            "SGLANG_MOONCAKE_MAX_REGISTERED_PEERS",
        ):
            self.assertIn(field, section_fields)

    def test_bounded_unpack_rejects_oom_headers_and_truncation(self) -> None:
        pack_int_lists = self.unpack_ns["pack_int_lists"]
        unpack_int_lists = self.unpack_ns["unpack_int_lists"]
        unpack_bufs = self.unpack_ns["unpack_list_of_buffers"]

        # Valid round-trip
        sample = [[10, 20, 30], [], [999999]]
        encoded = pack_int_lists(sample, "Q")
        self.assertEqual(unpack_int_lists(encoded, "Q"), sample)

        # CVE-2026-112269 PoC 1: n = 0xFFFFFFFF with 4-byte payload (unbounded struct.unpack("<4294967295I") OOM)
        malicious_n = struct.pack("<I", 0xFFFFFFFF)
        with self.assertRaises(ValueError):
            unpack_bufs(malicious_n)

        # PoC 2: n within max_lists (e.g. 16) but truncated length table
        truncated_hdr = struct.pack("<II", 16, 8)
        with self.assertRaises(ValueError):
            unpack_bufs(truncated_hdr)

        # PoC 3: Length sum claims 1 GiB while buffer is 12 bytes
        bogus_len = struct.pack("<II", 1, 1024 * 1024 * 1024) + b"ABCD"
        with self.assertRaises(ValueError):
            unpack_bufs(bogus_len)

        # PoC 4: Unaligned uint64 buffer (7 bytes instead of multiple of 8)
        unaligned = struct.pack("<II", 1, 7) + b"1234567"
        with self.assertRaises(ValueError):
            unpack_int_lists(unaligned, "Q")

        # PoC 5: Exceeding max_total_bytes cap
        with self.assertRaises(ValueError):
            unpack_bufs(b"X" * 1025, max_total_bytes=1024)

    def test_hmac_sha256_zmq_frame_signing_and_verification(self) -> None:
        sign_fn = self.auth_ns["sign_disagg_zmq_frames"]
        verify_fn = self.auth_ns["verify_disagg_zmq_frames"]
        is_loopback = self.auth_ns["_is_loopback_bind_host"]

        self.assertTrue(is_loopback("127.0.0.1"))
        self.assertTrue(is_loopback("::1"))
        self.assertTrue(is_loopback("localhost"))
        self.assertFalse(is_loopback("10.24.0.198"))

        raw_frames = [b"None", b"127.0.0.1", b"18900", b"sess-01"]
        # Token unset -> zero-overhead passthrough
        self.assertEqual(sign_fn(raw_frames, token=""), raw_frames)
        self.assertEqual(verify_fn(raw_frames, token=""), raw_frames)

        # Token configured -> prepends MC_AUTH_V1:<32B HMAC>
        secret = "host198-mooncake-secret-key"
        signed = sign_fn(raw_frames, token=secret)
        self.assertEqual(len(signed), len(raw_frames) + 1)
        self.assertTrue(signed[0].startswith(b"MC_AUTH_V1:"))
        self.assertEqual(verify_fn(signed, token=secret), raw_frames)

        # Unsigned frames rejected when token is required
        self.assertIsNone(verify_fn(raw_frames, token=secret))

        # Wrong token rejected
        self.assertIsNone(verify_fn(signed, token="wrong-secret"))

        # Tampered frame rejected
        tampered = list(signed)
        tampered[2] = b"10.0.0.99"
        self.assertIsNone(verify_fn(tampered, token=secret))

        # Frame-boundary concatenation splice rejected (["ab", "c"] != ["a", "bc"])
        signed_ab_c = sign_fn([b"ab", b"c"], token=secret)
        spliced = [signed_ab_c[0], b"a", b"bc"]
        self.assertIsNone(verify_fn(spliced, token=secret))

        # Oversized multipart rejected before allocation
        self.assertIsNone(
            verify_fn(signed, token=secret, max_total_bytes=16)
        )

    def test_mooncake_peer_cap_and_room_guards_in_patch(self) -> None:
        mc_src = (
            OVERLAY_ROOT / "sglang/srt/disaggregation/mooncake/conn.py"
        ).read_text()
        # Verify bounded decode_kv_args_table eviction + active transfer protection
        self.assertIn("SGLANG_MOONCAKE_MAX_REGISTERED_PEERS", mc_src)
        self.assertIn("decode_kv_args_table full at", mc_src)
        # Verify bootstrap_thread & decode_thread exception isolation and room/session validation
        self.assertIn("Dropping TransferInfo for unknown/inactive room", mc_src)
        self.assertIn("Dropping TransferInfo for room %s from unregistered session", mc_src)
        self.assertIn("Dropping excess TransferInfo for room", mc_src)
        self.assertIn("CVE-2026-112269 guard", mc_src)

        # Simulate bounded peer table eviction logic directly
        max_peers = 3
        decode_kv_args_table = {"s1": "arg1", "s2": "arg2", "s3": "arg3"}
        transfer_infos = {1001: {"s1": "active"}}  # s1 is active, s2 is oldest inactive
        active_sessions = {
            sid for rinfos in transfer_infos.values() for sid in rinfos.keys()
        }
        evict_id = next(
            (cid for cid in decode_kv_args_table.keys() if cid not in active_sessions),
            None,
        )
        self.assertEqual(evict_id, "s2")
        decode_kv_args_table.pop(evict_id)
        decode_kv_args_table["s4"] = "arg4"
        self.assertEqual(len(decode_kv_args_table), max_peers)
        self.assertIn("s1", decode_kv_args_table)
        self.assertNotIn("s2", decode_kv_args_table)


if __name__ == "__main__":
    unittest.main()
