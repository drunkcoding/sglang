"""Disjoint dual CUDA Green Context utilities for SM120 / Blackwell MoE + Side Stream.

On Blackwell (SM120 / SM100), placing a latency-sensitive side stream inside a
single Green Context while leaving heavy MoE kernels in the Primary Context can
still cause tail-latency violations when Primary Context blocks spill onto
carved SMs while the side stream is briefly idle.

This module partitions device SMs into two *disjoint* Green Contexts:
- ``main_stream``: ~80-85% of SMs for MoE Grouped GEMM & primary attention/GDN.
- ``side_stream``: ~15-20% of SMs (aligned to 8-SM granularity on SM120/SM100)
  for Qwen4 side-stream ops (shared expert, QSA indexer, PLE prefetch, GDN/HC
  async projections).

Both streams are created before CUDA Graph capture and installed into SGLang's
runtime stream registry (``get_stream("alt")``, ``get_stream("main_green")``,
``get_stream("ple_prefetch")``). If CUDA Green Context driver APIs are
unavailable (CPU-only, older driver, or unsupported platform), initialization
falls back cleanly to standard CUDA streams without failing startup.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GreenContextConfig:
    enabled: bool = False
    side_sm_ratio: float = 0.15
    side_sm_count: int = 0
    min_sm_granularity: int = 8
    min_side_sms: int = 8
    min_main_sms: int = 16

    @classmethod
    def from_envs(cls, sm_major: int = 12) -> "GreenContextConfig":
        from sglang.srt.environ import envs

        granularity = 8 if sm_major >= 10 else 2
        return cls(
            enabled=envs.SGLANG_ENABLE_GREEN_CTX.get(),
            side_sm_ratio=float(envs.SGLANG_GREEN_CTX_SIDE_SM_RATIO.get()),
            side_sm_count=int(envs.SGLANG_GREEN_CTX_SIDE_SM_COUNT.get()),
            min_sm_granularity=granularity,
            min_side_sms=granularity,
            min_main_sms=max(granularity * 2, 16),
        )


def compute_sm_split(
    total_sms: int, config: GreenContextConfig
) -> Tuple[int, int]:
    """Compute disjoint ``(main_sms, side_sms)`` aligned to hardware granularity.

    Guarantees:
    - ``side_sms`` is a positive multiple of ``config.min_sm_granularity``.
    - ``main_sms`` is a positive multiple of ``config.min_sm_granularity``.
    - ``main_sms + side_sms <= total_sms`` (strictly disjoint partitions).
    - Raises ``ValueError`` if ``total_sms`` is too small to split safely.
    """
    gran = max(1, int(config.min_sm_granularity))
    min_side = max(gran, ((int(config.min_side_sms) + gran - 1) // gran) * gran)
    min_main = max(gran, ((int(config.min_main_sms) + gran - 1) // gran) * gran)

    usable_sms = (int(total_sms) // gran) * gran
    if usable_sms < min_main + min_side:
        raise ValueError(
            f"total_sms={total_sms} too small for disjoint Green Context split "
            f"(need >= {min_main + min_side} with granularity={gran})"
        )

    if config.side_sm_count > 0:
        raw_side = int(config.side_sm_count)
    else:
        ratio = min(max(float(config.side_sm_ratio), 0.05), 0.50)
        raw_side = int(round(usable_sms * ratio))

    # Align side_sms to hardware granularity and clamp within [min_side, usable - min_main]
    side_sms = max(min_side, ((raw_side + gran // 2) // gran) * gran)
    side_sms = min(side_sms, usable_sms - min_main)
    side_sms = (side_sms // gran) * gran

    main_sms = ((usable_sms - side_sms) // gran) * gran
    if main_sms < min_main or side_sms < min_side or main_sms + side_sms > total_sms:
        raise ValueError(
            f"Invalid SM split ({main_sms}, {side_sms}) for total_sms={total_sms}"
        )
    return main_sms, side_sms


@dataclass
class DisjointGreenContextStreams:
    """Holds two disjoint CUDA Green Contexts and their bound PyTorch streams."""

    device_index: int
    total_sms: int
    main_sms: int
    side_sms: int
    main_stream: Any
    side_stream: Any
    is_green_ctx: bool = False
    _handles: Tuple[Any, ...] = ()


def _try_create_driver_green_ctx_streams(
    device_index: int, main_sms: int, side_sms: int
) -> Optional[Tuple[Any, Any, Tuple[Any, ...]]]:
    """Attempt to carve two disjoint Green Contexts via CUDA Driver API."""
    import torch

    # Prefer cuda.bindings.driver (CUDA 12.8+/13.x); fall back to cuda.cuda.
    driver = None
    try:
        from cuda.bindings import driver as cuda_driver  # type: ignore

        driver = cuda_driver
    except ImportError:
        try:
            from cuda import cuda as cuda_driver  # type: ignore

            driver = cuda_driver
        except ImportError:
            return None

    required = (
        "cuDeviceGet",
        "cuDeviceGetDevResource",
        "cuDevSmResourceSplitByCount",
        "cuDevResourceGenerateDesc",
        "cuGreenCtxCreate",
        "cuGreenCtxStreamCreate",
    )
    if not all(hasattr(driver, sym) for sym in required):
        return None

    def _check(res):
        err = res[0] if isinstance(res, tuple) else res
        if int(err) != 0:
            raise RuntimeError(f"CUDA driver call failed with status {err}")
        return res[1:] if isinstance(res, tuple) and len(res) > 1 else None

    (cu_dev,) = _check(driver.cuDeviceGet(device_index))
    (sm_res,) = _check(
        driver.cuDeviceGetDevResource(
            cu_dev, driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        )
    )

    # First carve side_sms, keeping remainder for main Green Context.
    side_groups, _, remainder = _check(
        driver.cuDevSmResourceSplitByCount(1, sm_res, 0, side_sms)
    )
    side_res = side_groups[0] if isinstance(side_groups, (list, tuple)) else side_groups

    # Second carve main_sms from the disjoint remainder (never Primary Context).
    main_groups, _, _ = _check(
        driver.cuDevSmResourceSplitByCount(1, remainder, 0, main_sms)
    )
    main_res = main_groups[0] if isinstance(main_groups, (list, tuple)) else main_groups

    (side_desc,) = _check(driver.cuDevResourceGenerateDesc([side_res], 1))
    (main_desc,) = _check(driver.cuDevResourceGenerateDesc([main_res], 1))

    flags = getattr(
        driver,
        "CU_GREEN_CTX_DEFAULT_STREAM",
        1,
    )
    (side_ctx,) = _check(driver.cuGreenCtxCreate(side_desc, cu_dev, flags))
    (main_ctx,) = _check(driver.cuGreenCtxCreate(main_desc, cu_dev, flags))

    stream_flags = getattr(driver, "CU_STREAM_NON_BLOCKING", 1)
    (side_cu_stream,) = _check(
        driver.cuGreenCtxStreamCreate(side_ctx, stream_flags, 0)
    )
    (main_cu_stream,) = _check(
        driver.cuGreenCtxStreamCreate(main_ctx, stream_flags, 0)
    )

    side_stream = torch.cuda.ExternalStream(
        int(side_cu_stream), device=torch.device("cuda", device_index)
    )
    main_stream = torch.cuda.ExternalStream(
        int(main_cu_stream), device=torch.device("cuda", device_index)
    )
    return main_stream, side_stream, (main_ctx, side_ctx, main_cu_stream, side_cu_stream)


def create_disjoint_green_ctx_streams(
    device_index: Optional[int] = None,
    config: Optional[GreenContextConfig] = None,
) -> Optional[DisjointGreenContextStreams]:
    """Create disjoint Main/Side Green Context streams on the active CUDA device."""
    try:
        import torch
    except ImportError:
        return None

    if not torch.cuda.is_available():
        return None

    dev_idx = torch.cuda.current_device() if device_index is None else int(device_index)
    props = torch.cuda.get_device_properties(dev_idx)
    total_sms = int(props.multi_processor_count)
    sm_major = int(props.major)
    cfg = config if config is not None else GreenContextConfig.from_envs(sm_major=sm_major)
    if not cfg.enabled:
        return None

    try:
        main_sms, side_sms = compute_sm_split(total_sms, cfg)
    except ValueError as exc:
        logger.warning("Skipping CUDA Green Context setup: %s", exc)
        return None

    try:
        created = _try_create_driver_green_ctx_streams(dev_idx, main_sms, side_sms)
    except Exception as exc:
        logger.warning(
            "CUDA Green Context driver initialization failed on device %d (%s); "
            "falling back to standard CUDA streams.",
            dev_idx,
            exc,
        )
        created = None

    if created is None:
        return DisjointGreenContextStreams(
            device_index=dev_idx,
            total_sms=total_sms,
            main_sms=main_sms,
            side_sms=side_sms,
            main_stream=torch.cuda.Stream(device=dev_idx),
            side_stream=torch.cuda.Stream(device=dev_idx),
            is_green_ctx=False,
        )

    main_stream, side_stream, handles = created
    logger.info(
        "Initialized disjoint CUDA Green Contexts on device %d (SM%d.%d, %d SMs): "
        "main=%d SMs, side=%d SMs.",
        dev_idx,
        props.major,
        props.minor,
        total_sms,
        main_sms,
        side_sms,
    )
    return DisjointGreenContextStreams(
        device_index=dev_idx,
        total_sms=total_sms,
        main_sms=main_sms,
        side_sms=side_sms,
        main_stream=main_stream,
        side_stream=side_stream,
        is_green_ctx=True,
        _handles=handles,
    )


def maybe_init_qwen4_green_ctx_streams(
    runtime_ctx: Any = None,
    config: Optional[GreenContextConfig] = None,
) -> Optional[DisjointGreenContextStreams]:
    """Register disjoint Green Context streams in SGLang runtime_context before
    Qwen4 layer construction and CUDA Graph capture.

    Installs:
    - ``alt`` -> ``side_stream`` (shared expert, QSA indexer, GDN/HC side ops)
    - ``ple_prefetch`` -> ``side_stream`` (PLE UVA/pinned prefetch)
    - ``main_green`` -> ``main_stream`` (disjoint MoE main partition)
    """
    if config is not None and not config.enabled:
        return None
    if config is None:
        from sglang.srt.environ import envs

        if not envs.SGLANG_ENABLE_GREEN_CTX.get():
            return None

    streams = create_disjoint_green_ctx_streams(config=config)
    if streams is None:
        return None

    if runtime_ctx is None:
        from sglang.srt.runtime_context import get_runtime_context

        runtime_ctx = get_runtime_context()

    runtime_ctx.set_stream("main_green", streams.main_stream)
    runtime_ctx.set_stream("alt", streams.side_stream)
    runtime_ctx.set_stream("ple_prefetch", streams.side_stream)
    # Keep handles alive on runtime_ctx buffers so CUDA contexts are not GC'd.
    if hasattr(runtime_ctx, "resources") and hasattr(runtime_ctx.resources, "buffers"):
        runtime_ctx.resources.buffers["qwen4_green_ctx"] = streams
    return streams


def get_main_green_stream_context(runtime_ctx: Any = None):
    """Return a stream context manager for ``main_green`` if registered, else nullcontext."""
    if runtime_ctx is None:
        try:
            from sglang.srt.runtime_context import get_runtime_context

            runtime_ctx = get_runtime_context()
        except Exception:
            return nullcontext()

    streams_map = getattr(getattr(runtime_ctx, "resources", None), "streams", None)
    if not streams_map or "main_green" not in streams_map:
        return nullcontext()

    import torch

    main_stream = streams_map["main_green"]
    current = torch.cuda.current_stream()
    if main_stream == current:
        return nullcontext()
    main_stream.wait_stream(current)
    return torch.cuda.stream(main_stream)
