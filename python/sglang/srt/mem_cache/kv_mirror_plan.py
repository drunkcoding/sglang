"""Physical row plans for the async KV host mirror.

A plan maps an absolute layer id to ``{component: (source_tensor, indices)}``.
All indices are 1D ``torch.long`` tensors on the same device as their source
tensor, and no plan builder changes the source buffers' byte layout. Plans
avoid device synchronization except for ``qwen4_plan``'s one-time boolean
compaction of index slots, which may synchronize the device and must therefore
run during setup, outside timed layers. Plans may be built from CPU tensors for
tests; ``AsyncKVHostPool`` still requires CUDA tensors when it consumes them.
"""

import torch


def _check_long_1d(name: str, tensor: torch.Tensor) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype != torch.long:
        raise ValueError(f"{name} must be torch.long, got {tensor.dtype}")
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {tuple(tensor.shape)}")
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty")


def _buffer(bufs, i: int, what: str) -> torch.Tensor:
    if bufs is None:
        raise ValueError(f"unsupported layout: missing {what}")
    if not isinstance(i, int) or i < 0 or i >= len(bufs):
        raise ValueError(f"unsupported layout: {what}[{i}] is out of range")
    buf = bufs[i]
    if not isinstance(buf, torch.Tensor):
        raise ValueError(f"unsupported layout: {what}[{i}] is not a tensor")
    return buf


def _pair(source: torch.Tensor, indices: torch.Tensor, what: str) -> tuple:
    """Validate one plan entry: valid row indices on the source's device."""
    if source.dim() < 1:
        raise ValueError(f"unsupported layout: {what} source has no row dimension")
    if source.numel() == 0:
        raise ValueError(f"unsupported layout: {what} source is empty")
    _check_long_1d(f"{what} indices", indices)
    if source.device != indices.device:
        raise ValueError(
            f"unsupported layout: {what} source is on {source.device} but "
            f"indices are on {indices.device}"
        )
    return source, indices


def qwen4_plan(pool, slots: torch.Tensor, positions: torch.Tensor) -> dict:
    """Per-layer plan for Qwen4-Exp QSA pools.

    ``slots`` address full-KV token rows and ``positions`` are the explicit
    zero-based logical token positions of those rows (``batch.positions``,
    never MRoPE); callers must always pass them. Full-KV ``k``/``v`` components
    mirror every slot. ``index`` mirrors only the tokens that end a compression
    group, ``(position + 1) % qsa_compress_ratio == 0``, and whose physical
    compressed row ``slot // qsa_compress_ratio`` is positive (physical padding
    slot 0 is inert and never mirrored). When no token qualifies, the ``index``
    component is omitted. Layers sharing a mapping index keep aliasing the same
    backing sources and the compacted index selection is shared by every layer.

    Compaction runs once per call and may synchronize the device; callers must
    build plans during setup, outside timed layers.
    """
    _check_long_1d("slots", slots)
    _check_long_1d("positions", positions)
    if positions.numel() != slots.numel():
        raise ValueError(
            f"positions length {positions.numel()} does not match slots "
            f"length {slots.numel()}"
        )
    if positions.device != slots.device:
        raise ValueError(
            f"positions are on {positions.device} but slots are on {slots.device}"
        )
    mapping = getattr(pool, "full_attention_layer_id_mapping", None)
    if not mapping:
        raise ValueError("empty qwen4 plan: no full attention layers")
    ratio = getattr(pool, "qsa_compress_ratio", None)
    if not isinstance(ratio, int) or ratio <= 0:
        raise ValueError(f"unsupported qsa_compress_ratio: {ratio!r}")
    full_kv_pool = getattr(pool, "full_kv_pool", None)
    k_buffers = getattr(full_kv_pool, "k_buffer", None)
    v_buffers = getattr(full_kv_pool, "v_buffer", None)
    index_buffers = getattr(pool, "qsa_compressed_k_buffer_pool", None)
    if k_buffers is None or v_buffers is None:
        raise ValueError(
            "unsupported full KV layout: expected full_kv_pool k_buffer and v_buffer"
        )
    if slots.numel() == 1:
        pos_val = int(positions.item())
        if pos_val < 0:
            raise ValueError("positions must be zero-based non-negative")
        if (pos_val + 1) % ratio == 0:
            comp_val = int(slots.item()) // ratio
            index_slots = (
                torch.tensor([comp_val], dtype=torch.long, device=slots.device)
                if comp_val > 0
                else None
            )
        else:
            index_slots = None
    else:
        if positions.is_cuda:
            torch._assert_async(
                (positions >= 0).all(), "positions must be zero-based non-negative"
            )
        elif bool((positions < 0).any().item()):
            raise ValueError("positions must be zero-based non-negative")
        compressed = slots // ratio
        keep = ((positions + 1) % ratio == 0) & (compressed > 0)
        # Compacted once here (setup, outside timed layers); shared as an alias by
        # every layer. Boolean indexing may synchronize the device.
        index_slots = compressed[keep]
        if index_slots.numel() == 0:
            index_slots = None
    plan = {}
    for layer_id, i in mapping.items():
        layer = int(layer_id)
        entry = {
            "k": _pair(
                _buffer(k_buffers, i, "full_kv_pool.k_buffer"),
                slots,
                f"layer {layer} k",
            ),
            "v": _pair(
                _buffer(v_buffers, i, "full_kv_pool.v_buffer"),
                slots,
                f"layer {layer} v",
            ),
        }
        index_source = _buffer(index_buffers, i, "qsa_compressed_k_buffer_pool")
        if index_slots is not None:
            entry["index"] = _pair(index_source, index_slots, f"layer {layer} index")
        plan[layer] = entry
    if not plan:
        raise ValueError("empty qwen4 plan")
    return plan


def _is_hisparse(kv) -> bool:
    try:
        from sglang.srt.mem_cache.base_hisparse_memory_pool import (
            HiSparseDevicePoolMappingMixin,
        )
    except Exception:
        return type(kv).__name__ == "HiSparseC4DevicePool"
    return isinstance(kv, HiSparseDevicePoolMappingMixin)


def deepseek_v41_plan(pool, full_pages: torch.Tensor, swa_pages: torch.Tensor) -> dict:
    """Physical page plan for DeepSeek-V4.1 compressed-KV and SWA pools."""
    _check_long_1d("full_pages", full_pages)
    _check_long_1d("swa_pages", swa_pages)
    if getattr(pool, "_unified_kv", False) or (
        getattr(pool, "unified_kv_pool", None) is not None
    ):
        raise ValueError("unsupported layout: unified KV")
    if (
        getattr(pool, "enable_hisparse", False)
        or getattr(pool, "hisparse", False)
        or any(
            _is_hisparse(kv)
            for kv in (getattr(pool, "kv_pools", None) or {}).values()
            if kv is not None
        )
    ):
        raise ValueError("unsupported layout: hisparse")

    stage_layer_ids = getattr(pool, "stage_layer_ids", None)
    if not stage_layer_ids:
        raise ValueError("empty deepseek_v41 plan: no stage layers")
    layer_mapping = getattr(pool, "layer_mapping", None)
    if layer_mapping is None:
        raise ValueError("unsupported layout: missing layer_mapping")
    page_size = getattr(pool, "page_size", None)
    if not isinstance(page_size, int) or page_size <= 0:
        raise ValueError(f"unsupported page_size: {page_size!r}")

    request_window = getattr(pool, "request_window", None)
    if request_window is not None:
        # The request window's state owns the SWA rows; never its workspace.
        swa_buffers = request_window.state.kv_buffer
    else:
        swa_pool = getattr(pool, "swa_kv_pool", None)
        if swa_pool is None:
            raise ValueError("unsupported layout: no SWA backing pool")
        swa_buffers = getattr(swa_pool, "kv_buffer", None)
    if swa_buffers is None:
        raise ValueError("unsupported layout: missing SWA kv_buffer")

    index_pools = getattr(pool, "index_pools", None) or {}
    for index in index_pools.values():
        if getattr(index, "uses_aiter_fp4_layout", False):
            raise ValueError("unsupported layout: split index buffer")
        if getattr(index, "index_k_page8", False):
            raise ValueError("unsupported layout: page-8 index buffer")
        if getattr(index, "index_k_with_scale_buffer", None) is None:
            raise ValueError("unsupported layout: missing fused index buffer")

    stage_start = pool._stage_start
    plan = {}
    for layer in stage_layer_ids:
        layer = int(layer)
        local = layer - stage_start
        entry = {
            "swa": _pair(
                _buffer(swa_buffers, local, "swa kv_buffer"),
                swa_pages,
                f"layer {layer} swa",
            ),
        }
        ratio, i, kv = layer_mapping[layer]
        if ratio:
            if kv is None:
                raise ValueError(f"unsupported layout: layer {layer} has no kv pool")
            if _is_hisparse(kv):
                raise ValueError("unsupported layout: hisparse")
            entry["kv"] = _pair(
                _buffer(getattr(kv, "kv_buffer", None), i, "kv.kv_buffer"),
                full_pages,
                f"layer {layer} kv",
            )
            index = index_pools.get(ratio)
            if index is not None:
                slots_per_full_page = page_size // ratio
                index_page_size = index.page_size
                if (
                    slots_per_full_page <= 0
                    or index_page_size <= 0
                    or slots_per_full_page % index_page_size != 0
                ):
                    raise ValueError(
                        "unsupported layout: full page does not tile index pages "
                        f"(page_size={page_size}, ratio={ratio}, "
                        f"index_page_size={index_page_size})"
                    )
                subpages = slots_per_full_page // index_page_size
                if subpages == 1:
                    index_pages = full_pages
                else:
                    offsets = torch.arange(
                        subpages, dtype=torch.long, device=full_pages.device
                    )
                    index_pages = (
                        full_pages.unsqueeze(1) * subpages + offsets
                    ).reshape(-1)
                entry["index"] = _pair(
                    _buffer(
                        index.index_k_with_scale_buffer,
                        i,
                        "index_k_with_scale_buffer",
                    ),
                    index_pages,
                    f"layer {layer} index",
                )
        plan[layer] = entry
    if not plan:
        raise ValueError("empty deepseek_v41 plan")
    return plan
