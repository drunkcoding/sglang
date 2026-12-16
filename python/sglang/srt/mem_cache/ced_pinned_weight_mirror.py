"""One-shot pinned-DRAM canonical mirror for immutable CED decoder weights.

Implements BatchGen's strictly unidirectional Host -> GPU weight movement:
- Snapshot decoder tensors (L20..39, norm, lm_head, DSpark draft model) into
  pinned host memory ONCE after startup weight loading & MXFP8 scale swizzling.
- On Phase 2 -> Phase 1 (pause("decoder_weights")): 0 bytes copied D2H.
- On Phase 1 -> Phase 2 (resume("decoder_weights")): physical HBM pages remap
  at identical virtual addresses and restore_all() streams pinned host tensors
  asynchronously H2D over PCIe/C2C.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class _MirroredTensorEntry:
    name: str
    device_tensor: torch.Tensor
    pinned_host_tensor: torch.Tensor
    nbytes: int


class PinnedDecoderWeightMirror:
    """Registry of immutable GPU weight tensors backed by one-shot pinned host copies."""

    def __init__(self, *, pin_memory: Optional[bool] = None) -> None:
        self._pin_memory = (
            torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        )
        self._entries: Dict[str, _MirroredTensorEntry] = {}
        self.d2h_bytes_on_pause: int = 0  # Invariant: strictly 0 B across phase switches
        self.h2d_restore_count: int = 0
        self.h2d_bytes_streamed: int = 0

    @property
    def total_mirrored_bytes(self) -> int:
        return sum(e.nbytes for e in self._entries.values())

    @property
    def num_tensors(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self.d2h_bytes_on_pause = 0
        self.h2d_restore_count = 0
        self.h2d_bytes_streamed = 0

    def register_tensor(self, key: str, tensor: torch.Tensor) -> None:
        if tensor is None or tensor.numel() == 0:
            return
        use_pin = self._pin_memory and tensor.device.type == "cuda"
        from sglang.srt.environ import envs

        if use_pin and envs.SGLANG_HICACHE_NUMA_LOCAL.get():
            from sglang.srt.mem_cache.numa_host_allocator import (
                alloc_socket_local_pinned_tensor,
            )

            cpu_copy = alloc_socket_local_pinned_tensor(
                tuple(tensor.shape),
                tensor.dtype,
                gpu_device=tensor.device,
                pin_memory=True,
            )
        else:
            cpu_copy = torch.empty(
                tensor.shape,
                dtype=tensor.dtype,
                device="cpu",
                pin_memory=use_pin,
            )
        cpu_copy.copy_(tensor.detach())
        nbytes = cpu_copy.numel() * cpu_copy.element_size()
        self._entries[key] = _MirroredTensorEntry(
            name=key,
            device_tensor=tensor,
            pinned_host_tensor=cpu_copy,
            nbytes=nbytes,
        )

    def register_module(self, prefix: str, module: nn.Module) -> int:
        """Snapshot all parameters, buffers, and post-load attributes of ``module``."""
        seen_ptrs = set()
        added_bytes = 0

        def _maybe_add(subkey: str, t: object) -> None:
            nonlocal added_bytes
            if not isinstance(t, torch.Tensor) or t.numel() == 0:
                return
            ptr_sig = (t.data_ptr(), t.numel(), t.dtype)
            if ptr_sig in seen_ptrs:
                return
            seen_ptrs.add(ptr_sig)
            self.register_tensor(f"{prefix}.{subkey}", t)
            added_bytes += t.numel() * t.element_size()

        for name, param in module.named_parameters(recurse=True):
            _maybe_add(f"param.{name}", param.data)
        for name, buf in module.named_buffers(recurse=True):
            _maybe_add(f"buf.{name}", buf)

        # Capture post-load auxiliary tensors stored as plain attributes
        # (e.g. _input_layernorm_weight_bf16, mega_shared_l1_weights).
        for submod_name, submod in module.named_modules():
            sub_prefix = f"attr.{submod_name}" if submod_name else "attr"
            for attr_name, attr_val in vars(submod).items():
                if attr_name.startswith("_") and attr_name not in (
                    "_input_layernorm_weight_bf16",
                    "_post_attention_layernorm_weight_bf16",
                ):
                    continue
                if isinstance(attr_val, torch.Tensor):
                    _maybe_add(f"{sub_prefix}.{attr_name}", attr_val)
                elif isinstance(attr_val, tuple) and all(
                    isinstance(x, torch.Tensor) for x in attr_val
                ):
                    for idx, item in enumerate(attr_val):
                        _maybe_add(f"{sub_prefix}.{attr_name}.{idx}", item)

        return added_bytes

    def restore_all(
        self,
        *,
        non_blocking: bool = True,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> int:
        """Stream all registered canonical pinned tensors back into remapped GPU HBM."""
        restored_bytes = 0
        ctx = torch.cuda.stream(stream) if (stream is not None and torch.cuda.is_available()) else None
        if ctx is not None:
            ctx.__enter__()
        try:
            with torch.no_grad():
                for entry in self._entries.values():
                    entry.device_tensor.data.copy_(
                        entry.pinned_host_tensor,
                        non_blocking=non_blocking and entry.device_tensor.is_cuda,
                    )
                    restored_bytes += entry.nbytes
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)

        self.h2d_restore_count += 1
        self.h2d_bytes_streamed += restored_bytes
        logger.info(
            "CED PinnedDecoderWeightMirror restored %d tensors (%.2f GiB) H2D; cumulative D2H = %d B.",
            len(self._entries),
            restored_bytes / (1024**3),
            self.d2h_bytes_on_pause,
        )
        return restored_bytes


_GLOBAL_CED_WEIGHT_MIRROR: Optional[PinnedDecoderWeightMirror] = None


def get_global_ced_weight_mirror() -> PinnedDecoderWeightMirror:
    global _GLOBAL_CED_WEIGHT_MIRROR
    if _GLOBAL_CED_WEIGHT_MIRROR is None:
        _GLOBAL_CED_WEIGHT_MIRROR = PinnedDecoderWeightMirror()
    return _GLOBAL_CED_WEIGHT_MIRROR
