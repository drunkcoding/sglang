"""Unit tests for Patch 05 (Socket-Local NUMA HiCache & CEDPinnedWeightMirror) and CED Wave Sizer."""

from __future__ import annotations

import mmap
import pathlib
import sys
import threading
import unittest
from typing import Iterable, List, Optional, Set

WORK_ROOT = pathlib.Path("/tmp/sglang-batchgen-dsv41-offline")
for _p in (WORK_ROOT / "overlay", WORK_ROOT / "benchmarks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from sglang.srt.mem_cache.numa_host_allocator import (
    SocketLocalNumaHostTensorAllocator,
    SocketLocalNumaSeams,
    normalize_pci_bus_id,
    parse_cpulist,
    parse_vma_numa_maps_line,
    resolve_target_numa_node,
)
import ced_wave_sizer


class FakeLinuxDualSocketSeams(SocketLocalNumaSeams):
    """Simulates host198 dual-socket EPYC 9965 (2x 192 threads, GPUs 0-3 on Node 0, GPUs 4-7 on Node 1)."""

    def __init__(self, *, gpu_idx: int = 5, remote_leak_pages: int = 0) -> None:
        self.gpu_idx = gpu_idx
        self.remote_leak_pages = remote_leak_pages
        self.caller_affinity: Set[int] = set(range(0, 384))
        self.thread_affinities: dict[int, Set[int]] = {}
        self.worker_touch_cpus: Optional[Set[int]] = None
        self.last_addr: int = 0
        self.last_pages: int = 0

    def is_linux(self) -> bool:
        return True

    def current_cuda_pci_bus_id(self, device_index: Optional[int] = None) -> Optional[str]:
        idx = self.gpu_idx if device_index is None else int(device_index)
        return f"00000000:{0x10 + idx:02X}:00.0"

    def read_pci_numa_node(self, pci_bus_id: str, sys_root: str = "/sys") -> Optional[int]:
        norm = normalize_pci_bus_id(pci_bus_id)
        bus_hex = int(norm.split(":")[1], 16)
        gpu_id = bus_hex - 0x10
        return 0 if gpu_id < 4 else 1

    def read_node_cpulist(self, numa_node: int, sys_root: str = "/sys") -> List[int]:
        if numa_node == 0:
            return parse_cpulist("0-95,192-287")
        if numa_node == 1:
            return parse_cpulist("96-191,288-383")
        return []

    def get_thread_affinity(self) -> Set[int]:
        tid = threading.get_ident()
        return set(self.thread_affinities.get(tid, self.caller_affinity))

    def set_thread_affinity(self, cpus: Iterable[int]) -> None:
        tid = threading.get_ident()
        self.thread_affinities[tid] = set(int(c) for c in cpus)

    def populate_first_touch(self, mm, address: int, nbytes: int) -> None:
        tid = threading.get_ident()
        self.worker_touch_cpus = set(self.thread_affinities.get(tid, self.caller_affinity))
        self.last_addr = address
        self.last_pages = max(1, nbytes // getattr(mmap, "PAGESIZE", 4096))

    def read_self_numa_maps(self) -> str:
        node = 0 if self.gpu_idx < 4 else 1
        other = 1 - node
        local_p = max(0, self.last_pages - self.remote_leak_pages)
        return (
            f"{self.last_addr:x} default anon={self.last_pages} dirty={self.last_pages} "
            f"N{node}={local_p} N{other}={self.remote_leak_pages} kernelpagesize_kB=4\n"
        )


class TestSocketLocalNumaAllocatorAndWaveSizer(unittest.TestCase):
    def test_cpulist_pci_and_numa_maps_parsers(self) -> None:
        cpus = parse_cpulist("0-3, 8, 192-194")
        self.assertEqual(cpus, [0, 1, 2, 3, 8, 192, 193, 194])
        self.assertEqual(normalize_pci_bus_id("00000000:3B:00.0"), "0000:3b:00.0")
        self.assertEqual(normalize_pci_bus_id("c1:00.0"), "0000:c1:00.0")

        sample_maps = (
            "7f8a10000000 default file=/dev/zero\\040(deleted) dirty=1024 N0=1000 N1=24 kernelpagesize_kB=4\n"
        )
        parsed = parse_vma_numa_maps_line(sample_maps, 0x7F8A10000000)
        self.assertEqual(parsed, {0: 1000, 1: 24})

    def test_socket_local_first_touch_preserves_caller_affinity_and_proves_residency(self) -> None:
        seams = FakeLinuxDualSocketSeams(gpu_idx=6, remote_leak_pages=0)
        caller_tid = threading.get_ident()
        self.assertEqual(resolve_target_numa_node(seams=seams), 1)

        alloc = SocketLocalNumaHostTensorAllocator(
            strict_proof=True, min_local_ratio=0.90, seams=seams
        )
        mm, addr, alloc_bytes, node = alloc.allocate_raw_mapping(64 * 4096)
        try:
            self.assertEqual(node, 1)
            # Worker thread bound strictly to Socket 1 CPUs (96-191, 288-383)
            self.assertEqual(
                seams.worker_touch_cpus,
                set(parse_cpulist("96-191,288-383")),
            )
            # Caller thread affinity was never mutated
            self.assertNotIn(caller_tid, seams.thread_affinities)
            proof = alloc.last_proofs["pre_register"]
            self.assertTrue(proof.passed)
            self.assertAlmostEqual(proof.local_ratio, 1.0)
        finally:
            mm.close()

    def test_strict_proof_fails_closed_on_remote_socket_leakage(self) -> None:
        # 20 out of 64 pages leaked onto remote socket -> local_ratio = 44/64 = 0.6875 < 0.90
        seams = FakeLinuxDualSocketSeams(gpu_idx=1, remote_leak_pages=20)
        alloc = SocketLocalNumaHostTensorAllocator(
            strict_proof=True, min_local_ratio=0.90, seams=seams
        )
        with self.assertRaises(RuntimeError):
            alloc.allocate_raw_mapping(64 * 4096)

    def test_ced_wave_sizer_numa_vs_cross_socket_and_straggler_blow(self) -> None:
        local_plan = ced_wave_sizer.optimize_ced_wave(
            ced_wave_sizer.WaveSizingInputs(
                prompt_len=4096,
                output_len=512,
                straggler_fraction=0.08,
                host_dram_gib=128.0,
                numa_socket_local=True,
            )
        )
        remote_plan = ced_wave_sizer.optimize_ced_wave(
            ced_wave_sizer.WaveSizingInputs(
                prompt_len=4096,
                output_len=512,
                straggler_fraction=0.08,
                host_dram_gib=128.0,
                numa_socket_local=False,
            )
        )
        self.assertEqual(local_plan.n_prefix_tokens, 3840)
        self.assertEqual(local_plan.max_prompts_in_host_dram, 40215)
        self.assertLess(
            local_plan.phase2_swap_latency_s, remote_plan.phase2_swap_latency_s
        )
        self.assertGreater(
            local_plan.estimated_ced_output_tps, remote_plan.estimated_ced_output_tps
        )
        self.assertGreater(local_plan.estimated_speedup, 1.50)
        self.assertTrue(32 <= local_plan.recommended_b_low <= 128)


if __name__ == "__main__":
    unittest.main()
