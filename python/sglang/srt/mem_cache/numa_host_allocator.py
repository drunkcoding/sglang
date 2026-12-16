"""Socket-local NUMA pinned host allocator for HiCache & CEDPinnedWeightMirror.

Adapted from GuanJuma/MoEWithCPU (`tools/target_kit/numa.py` and
`src/moecpu/sglang_compat/cpu_numa_token.py`) with three CED-specific adaptations
for GPU-driven PCIe Gen5 DMA on dual-socket servers (such as host198:
2x AMD EPYC 9965 + 8x RTX PRO 5000 72GB SM120, GPUs 0-3 on NUMA 0, GPUs 4-7 on NUMA 1):

  1. **100% Socket-Local Placement (vs. MoEWithCPU's 50/50 Dual-Socket Striping)**:
     MoEWithCPU's `NumaPageGroupAllocator` stripes 256 KiB groups across both sockets
     to feed dual-socket CPU AVX512 DSA decode threads. For GPU-driven CED Phase-2
     weight remaps and Phase-3 HiCache H2D prefetches, 100% of a rank's host buffers
     must reside on that GPU's local PCIe root-complex NUMA node to avoid cross-socket
     AMD Infinity Fabric (xGMI) traffic.
  2. **Seccomp-Safe Affinity-Isolated First-Touch**:
     Container seccomp profiles often block `set_mempolicy(2)` / `mbind(2)`. Spawning
     a short-lived worker thread pinned via `os.sched_setaffinity(0, node_cpus)` to
     execute `MADV_POPULATE_WRITE` / `memset` faults physical pages onto the local
     socket's DDR5 channels without mutating the caller thread's CPU mask.
  3. **Hugepage Compatibility + `/proc/self/numa_maps` Locality Proof**:
     Preserves `2 MiB` / `1 GiB` hugepage mappings for IOMMU/GPU TLB reach (unlike
     `MADV_NOHUGEPAGE` in `cpu_numa_token.py`) and verifies VMA page locality (`>= 0.90`
     local share) before and after `cudaHostRegister` when `SGLANG_HICACHE_NUMA_STRICT_PROOF=1`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import dataclasses
import logging
import math
import mmap
import os
import re
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from sglang.srt.mem_cache.pool_host.common import (
        HostTensorAllocator as _BaseHostTensorAllocator,
    )
except Exception:  # pragma: no cover - stdlib-only unit-test fallback
    class _BaseHostTensorAllocator:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.dtype = None
            self.dims = None


def _get_numa_node_override() -> Optional[int]:
    try:
        from sglang.srt.environ import envs

        val = envs.SGLANG_HICACHE_NUMA_NODE_OVERRIDE.get()
        return int(val) if val is not None else None
    except Exception:
        raw = os.getenv("SGLANG_HICACHE_NUMA_NODE_OVERRIDE")
        return int(raw) if raw not in (None, "", "None") else None


def _get_numa_strict_proof_default() -> bool:
    try:
        from sglang.srt.environ import envs

        return bool(envs.SGLANG_HICACHE_NUMA_STRICT_PROOF.get())
    except Exception:
        raw = (os.getenv("SGLANG_HICACHE_NUMA_STRICT_PROOF") or "").strip().lower()
        return raw in ("1", "true", "yes", "on")

logger = logging.getLogger(__name__)

_PROT_RW = mmap.PROT_READ | mmap.PROT_WRITE
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0x08000)
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)


@dataclasses.dataclass(frozen=True)
class NumaLocalityProof:
    phase: str
    target_node: int
    address: int
    nbytes: int
    pages_by_node: Dict[int, int]
    local_ratio: float
    passed: bool


def parse_cpulist(text: str) -> List[int]:
    """Parse Linux sysfs cpulist format (e.g. '0-95,192-287') into sorted CPU IDs."""
    cpus: Set[int] = set()
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    for part in cleaned.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo or lo < 0:
                raise ValueError(f"Invalid CPU range {part!r} in cpulist {text!r}")
            cpus.update(range(lo, hi + 1))
        else:
            val = int(part)
            if val < 0:
                raise ValueError(f"Negative CPU ID {val} in cpulist {text!r}")
            cpus.add(val)
    return sorted(cpus)


def normalize_pci_bus_id(pci_bus_id: str) -> str:
    """Normalize NVML/CUDA PCI bus ID (e.g. '00000000:3B:00.0') to sysfs '0000:3b:00.0'."""
    pci = pci_bus_id.strip().lower()
    if pci.count(":") == 1:
        pci = "0000:" + pci
    return re.sub(r"^0{5,8}:", "0000:", pci)


def parse_vma_numa_maps_line(numa_maps_text: str, target_addr: int) -> Dict[int, int]:
    """Extract per-node resident page counts for the VMA containing `target_addr`."""
    for line in (numa_maps_text or "").splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        try:
            vma_start = int(parts[0], 16)
        except ValueError:
            continue
        if vma_start == target_addr:
            out: Dict[int, int] = {}
            for node_s, pages_s in re.findall(r"\bN(\d+)=(\d+)", line):
                out[int(node_s)] = out.get(int(node_s), 0) + int(pages_s)
            return out
    return {}


class SocketLocalNumaSeams:
    """Platform seam layer (following MoEWithCPU's DefaultSeams pattern for deterministic unit testing)."""

    def is_linux(self) -> bool:
        return sys.platform == "linux"

    def current_cuda_pci_bus_id(self, device_index: Optional[int] = None) -> Optional[str]:
        try:
            import torch

            if not torch.cuda.is_available():
                return None
            idx = torch.cuda.current_device() if device_index is None else int(device_index)
            props = torch.cuda.get_device_properties(idx)
            domain = getattr(props, "pci_domain_id", 0)
            bus = getattr(props, "pci_bus_id", None)
            dev = getattr(props, "pci_device_id", 0)
            if bus is not None:
                return f"{domain:04x}:{bus:02x}:{dev:02x}.0"
        except Exception:
            pass
        return None

    def read_pci_numa_node(self, pci_bus_id: str, sys_root: str = "/sys") -> Optional[int]:
        norm = normalize_pci_bus_id(pci_bus_id)
        p = Path(sys_root) / "bus" / "pci" / "devices" / norm / "numa_node"
        try:
            val = int(p.read_text().strip())
            return val if val >= 0 else None
        except (OSError, ValueError):
            return None

    def read_node_cpulist(self, numa_node: int, sys_root: str = "/sys") -> List[int]:
        p = Path(sys_root) / "devices" / "system" / "node" / f"node{numa_node}" / "cpulist"
        try:
            return parse_cpulist(p.read_text())
        except (OSError, ValueError):
            return []

    def get_thread_affinity(self) -> Set[int]:
        if hasattr(os, "sched_getaffinity"):
            return set(os.sched_getaffinity(0))
        return set()

    def set_thread_affinity(self, cpus: Iterable[int]) -> None:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(int(c) for c in cpus))

    def mmap_shared_anonymous(self, alloc_bytes: int) -> mmap.mmap:
        return mmap.mmap(
            -1,
            alloc_bytes,
            flags=mmap.MAP_SHARED | mmap.MAP_ANONYMOUS,
            prot=_PROT_RW,
        )

    def buffer_address(self, mm: Any) -> int:
        return ctypes.addressof(ctypes.c_char.from_buffer(mm))

    def populate_first_touch(self, mm: Any, address: int, nbytes: int) -> None:
        try:
            mm.madvise(_MADV_POPULATE_WRITE)
            return
        except (AttributeError, OSError, ValueError):
            pass
        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        libc = ctypes.CDLL(libc_name, use_errno=True)
        libc.memset(ctypes.c_void_p(address), ctypes.c_int(0), ctypes.c_size_t(nbytes))

    def read_self_numa_maps(self) -> str:
        try:
            return Path("/proc/self/numa_maps").read_text(errors="replace")
        except OSError:
            return ""


def resolve_target_numa_node(
    *,
    seams: Optional[SocketLocalNumaSeams] = None,
    device_index: Optional[int] = None,
    explicit_node: Optional[int] = None,
) -> Optional[int]:
    """Resolve target NUMA node: explicit arg > SGLANG_HICACHE_NUMA_NODE_OVERRIDE > GPU PCI sysfs."""
    if explicit_node is not None:
        return int(explicit_node)
    override = _get_numa_node_override()
    if override is not None and int(override) >= 0:
        return int(override)
    s = seams or SocketLocalNumaSeams()
    pci = s.current_cuda_pci_bus_id(device_index=device_index)
    if pci:
        node = s.read_pci_numa_node(pci)
        if node is not None:
            return node
    # Heuristic fallback on dual-socket 8-GPU servers when sysfs PCI ID isn't exposed inside container
    if device_index is not None and s.is_linux():
        n0_cpus = s.read_node_cpulist(0)
        n1_cpus = s.read_node_cpulist(1)
        if n0_cpus and n1_cpus:
            return 0 if int(device_index) < 4 else 1
    return None


class SocketLocalNumaHostTensorAllocator(_BaseHostTensorAllocator):
    """HiCache HostTensorAllocator that faults all physical pages onto the rank GPU's local NUMA socket."""

    def __init__(
        self,
        *,
        numa_node: Optional[int] = None,
        device_index: Optional[int] = None,
        strict_proof: Optional[bool] = None,
        min_local_ratio: float = 0.90,
        seams: Optional[SocketLocalNumaSeams] = None,
    ) -> None:
        super().__init__()
        self._seams = seams or SocketLocalNumaSeams()
        self._explicit_node = numa_node
        self._device_index = device_index
        self._strict_proof = (
            _get_numa_strict_proof_default()
            if strict_proof is None
            else bool(strict_proof)
        )
        self._min_local_ratio = float(min_local_ratio)
        self.last_proofs: Dict[str, NumaLocalityProof] = {}
        self.target_numa_node: Optional[int] = None

    def _first_touch_on_node(
        self, mm: Any, address: int, alloc_bytes: int, target_node: int
    ) -> None:
        allowed_now = self._seams.get_thread_affinity()
        node_cpus = set(self._seams.read_node_cpulist(target_node))
        effective_cpus = sorted(node_cpus & allowed_now) if allowed_now else sorted(node_cpus)
        if not effective_cpus:
            if self._strict_proof:
                raise RuntimeError(
                    f"NUMA node {target_node} has zero allowed CPUs in current cpuset "
                    f"(node_cpus_count={len(node_cpus)}, allowed_count={len(allowed_now)})"
                )
            logger.warning(
                "SocketLocalNumaHostTensorAllocator: no allowed CPUs on NUMA node %d; "
                "falling back to caller-thread first-touch.",
                target_node,
            )
            self._seams.populate_first_touch(mm, address, alloc_bytes)
            return

        errors: List[BaseException] = []

        def _touch_worker() -> None:
            try:
                self._seams.set_thread_affinity(effective_cpus)
                self._seams.populate_first_touch(mm, address, alloc_bytes)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(
            target=_touch_worker,
            name=f"sglang-numa{target_node}-first-touch",
            daemon=True,
        )
        t.start()
        t.join()
        if errors:
            raise RuntimeError(
                f"Socket-local first-touch failed on NUMA node {target_node}: {errors[0]}"
            ) from errors[0]

    def verify_locality(
        self, address: int, nbytes: int, target_node: int, *, phase: str = "pre_register"
    ) -> NumaLocalityProof:
        maps_txt = self._seams.read_self_numa_maps()
        by_node = parse_vma_numa_maps_line(maps_txt, address)
        tot_pages = sum(by_node.values())
        local_pages = by_node.get(target_node, 0)
        ratio = (local_pages / tot_pages) if tot_pages > 0 else 0.0
        passed = tot_pages > 0 and ratio >= self._min_local_ratio
        proof = NumaLocalityProof(
            phase=phase,
            target_node=target_node,
            address=address,
            nbytes=nbytes,
            pages_by_node=by_node,
            local_ratio=ratio,
            passed=passed,
        )
        self.last_proofs[phase] = proof
        if self._strict_proof and not passed:
            raise RuntimeError(
                f"NUMA locality proof failed ({phase}) for VMA {address:#x} ({nbytes} B): "
                f"target_node={target_node}, local_ratio={ratio:.4f} < {self._min_local_ratio:.2f}, "
                f"pages_by_node={by_node}"
            )
        return proof

    def allocate_raw_mapping(
        self, nbytes: int
    ) -> Tuple[Any, int, int, Optional[int]]:
        page_sz = getattr(mmap, "PAGESIZE", 4096)
        alloc_bytes = max(page_sz, math.ceil(nbytes / page_sz) * page_sz)
        target_node = resolve_target_numa_node(
            seams=self._seams,
            device_index=self._device_index,
            explicit_node=self._explicit_node,
        )
        self.target_numa_node = target_node
        mm = self._seams.mmap_shared_anonymous(alloc_bytes)
        addr = self._seams.buffer_address(mm)
        if target_node is not None and self._seams.is_linux():
            self._first_touch_on_node(mm, addr, alloc_bytes, target_node)
            self.verify_locality(addr, alloc_bytes, target_node, phase="pre_register")
        else:
            self._seams.populate_first_touch(mm, addr, alloc_bytes)
        return mm, addr, alloc_bytes, target_node

    def allocate(self, dims: tuple, dtype: Any, device: str = "cpu") -> Any:
        assert device == "cpu", f"SocketLocalNumaHostTensorAllocator requires cpu, got {device!r}"
        import torch

        self.dtype = dtype
        self.dims = dims
        numel = math.prod(int(d) for d in dims)
        itemsize = torch.empty((), dtype=dtype).element_size()
        nbytes = numel * itemsize
        mm, addr, alloc_bytes, target_node = self.allocate_raw_mapping(nbytes)
        tensor = torch.frombuffer(mm, dtype=dtype, count=numel).reshape(dims)
        logger.debug(
            "SocketLocalNumaHostTensorAllocator: allocated %.2f MiB at %#x on NUMA node %s",
            alloc_bytes / (1024**2),
            addr,
            target_node,
        )
        return tensor


def alloc_socket_local_pinned_tensor(
    shape: Sequence[int],
    dtype: Any,
    *,
    gpu_device: Any = None,
    pin_memory: bool = True,
    seams: Optional[SocketLocalNumaSeams] = None,
) -> Any:
    """Allocate a socket-local NUMA host tensor and pin it with `cudaHostRegister` for zero-xGMI H2D DMA."""
    import torch

    dev_idx: Optional[int] = None
    if gpu_device is not None:
        dev = torch.device(gpu_device)
        if dev.type == "cuda":
            dev_idx = torch.cuda.current_device() if dev.index is None else int(dev.index)

    alloc = SocketLocalNumaHostTensorAllocator(device_index=dev_idx, seams=seams)
    tensor = alloc.allocate(tuple(int(d) for d in shape), dtype=dtype, device="cpu")
    if pin_memory and torch.cuda.is_available():
        from sglang.srt.mem_cache.pool_host.common import _cuda_host_register

        _cuda_host_register(tensor)
        if alloc.target_numa_node is not None and alloc._seams.is_linux():
            alloc.verify_locality(
                tensor.data_ptr(),
                tensor.numel() * tensor.element_size(),
                alloc.target_numa_node,
                phase="post_register",
            )
    return tensor
