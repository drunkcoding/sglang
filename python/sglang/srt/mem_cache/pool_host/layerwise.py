"""Native HiCache host-pool rows for the per-layer async KV host mirror.

Ownership and injection contract
--------------------------------
* Every host byte mirrored by ``AsyncKVHostPool`` lives in an existing native
  ``DeepSeekV4PagedHostPool`` (``layout="layer_first"``, with
  ``slot_page_size == page_size > 0``).  Host rows are physical page rows;
  token reservations go through ``alloc_paged_token_slots``.  No private
  pinned buffer or gathered GPU tensor is ever created here.
* A native pool groups one or more host layers that share the pool's request
  table and therefore the same physical host row ids.  Slots are reserved only
  through the pool's own ``alloc_paged_token_slots`` and released only through
  ``release_paged_token_slots`` (once per request, from ``close()``).  The
  per-request table is a CPU int64 ``[1, capacity_pages * slot_page_size]``
  array initially ``-1`` with CPU int64 allocated lengths initially ``0``;
  the native calls always use local row 0 and the external request identity is
  kept separately.
* Callers may inject existing native pools with explicit host-layer bindings
  as ``{layer: {component: (pool, host_layer)}}``, flat
  ``{(layer, component): (pool, host_layer)}``, or ``NativeLayerBinding``
  objects.  A binding names the host layer inside the native pool whose
  ``device_buffers`` row ids match the plan source rows.  If no bindings are
  supplied, the bounded factory creates independent native pools lazily, once
  per component/row layout, for isolated benchmarks (8192 rows by default for
  Qwen plans, 256 pages plus the first step for DeepSeek plans).
* Device row ids map to persistent host row reservations for the lifetime of
  the request: unseen device rows are appended through the native allocator,
  repeated rows refresh the same host slot, and components omitted from a step
  keep their reservation history.  CPU index resolution and host row allocation
  run only while preparing a step, never in the timed per-layer publish path.
* A changed source stride/layout requires a new binding (or a factory pool for
  the new layout); an unchanged source shape may rebind a new tensor to the
  same host slot ids.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from sglang.srt.mem_cache.memory_pool_host import DeepSeekV4PagedHostPool

__all__ = [
    "NativeLayerBinding",
    "LayerwiseHostOwner",
    "DEFAULT_QWEN_ROWS",
    "DEFAULT_DEEPSEEK_PAGES",
]

_ALIGNMENT = 8
DEFAULT_QWEN_ROWS = 8192
DEFAULT_DEEPSEEK_PAGES = 256


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _native_pool_geometry(pool, where: str):
    """Validate the small native pool surface this owner relies on."""
    if pool is None:
        raise ValueError(f"{where}: missing native host pool")
    if getattr(pool, "layout", None) != "layer_first":
        raise ValueError(
            f"{where}: native host pool must use layer_first layout, "
            f"got {getattr(pool, 'layout', None)!r}"
        )
    for name in (
        "backup_rows_per_layer",
        "alloc_paged_token_slots",
        "release_paged_token_slots",
    ):
        if not callable(getattr(pool, name, None)):
            raise ValueError(f"{where}: native host pool lacks {name}()")
    if getattr(pool, "dtype", None) != torch.uint8:
        raise ValueError(f"{where}: native host pool must store uint8 rows")
    item_bytes = getattr(pool, "item_bytes", None)
    if not _is_int(item_bytes) or item_bytes <= 0 or item_bytes % _ALIGNMENT != 0:
        raise ValueError(
            f"{where}: native item_bytes must be a positive multiple of "
            f"{_ALIGNMENT}, got {item_bytes!r}"
        )
    slot_page_size = getattr(pool, "slot_page_size", None)
    page_size = getattr(pool, "page_size", None)
    if (
        not _is_int(slot_page_size)
        or not _is_int(page_size)
        or slot_page_size <= 0
        or slot_page_size != page_size
    ):
        raise ValueError(
            f"{where}: native host pool requires positive slot_page_size == "
            f"page_size, got slot_page_size={slot_page_size!r}, "
            f"page_size={page_size!r}"
        )
    num_host_pages = getattr(pool, "num_host_pages", None)
    if not _is_int(num_host_pages) or num_host_pages <= 0:
        raise ValueError(
            f"{where}: native host pool has invalid capacity {num_host_pages!r}"
        )
    layer_num = getattr(pool, "layer_num", None)
    data_refs = getattr(pool, "data_refs", None)
    device_buffers = getattr(pool, "device_buffers", None)
    if (
        not _is_int(layer_num)
        or layer_num <= 0
        or not isinstance(data_refs, (list, tuple))
        or not isinstance(device_buffers, (list, tuple))
        or len(data_refs) < layer_num
        or len(device_buffers) < layer_num
    ):
        raise ValueError(
            f"{where}: native host pool must expose data_refs and "
            "device_buffers for every layer"
        )
    return item_bytes, num_host_pages, layer_num, slot_page_size


def _device_row_view(source: torch.Tensor, where: str):
    """Return a zero-copy (rows, item_bytes) uint8 view of ``source``."""
    if not torch.is_tensor(source):
        raise ValueError(f"{where}: source must be a tensor")
    if not source.is_cuda:
        raise ValueError(f"{where}: source must be a CUDA tensor")
    if source.dim() < 1 or source.shape[0] <= 0:
        raise ValueError(f"{where}: source must have a positive row dimension")
    if not source.is_contiguous():
        raise ValueError(
            f"{where}: source must be contiguous; a changed stride/layout "
            "requires a new binding"
        )
    row_elements = 1
    for dim in source.shape[1:]:
        row_elements *= int(dim)
    row_bytes = row_elements * source.element_size()
    if row_bytes <= 0 or row_bytes % _ALIGNMENT != 0:
        raise ValueError(
            f"{where}: row width {row_bytes} must be a positive multiple of "
            f"{_ALIGNMENT} (8-byte multiples)"
        )
    if source.data_ptr() % _ALIGNMENT != 0:
        raise ValueError(
            f"{where}: source data_ptr is not 8-byte aligned " f"({source.data_ptr()})"
        )
    view = source.detach().view(-1).view(torch.uint8).view(source.shape[0], row_bytes)
    if view.data_ptr() != source.data_ptr() or not view.is_contiguous():
        raise RuntimeError(f"{where}: failed to build a zero-copy device row view")
    return view, row_bytes


def _layout_signature(source: torch.Tensor, row_bytes: int):
    return (
        source.dtype,
        tuple(int(dim) for dim in source.shape),
        tuple(int(stride) for stride in source.stride()),
        source.device,
        row_bytes,
    )


def _layout_matches(source: torch.Tensor, layout) -> bool:
    return (
        source.dtype == layout[0]
        and source.shape == layout[1]
        and source.stride() == layout[2]
        and source.device == layout[3]
    )


class NativeLayerBinding:
    """Explicit binding of one plan (layer, component) to a native host layer."""

    __slots__ = ("pool", "host_layer")

    def __init__(self, pool, host_layer: int):
        if not _is_int(host_layer) or host_layer < 0:
            raise ValueError(
                f"host_layer must be a non-negative int, got {host_layer!r}"
            )
        self.pool = pool
        self.host_layer = int(host_layer)

    def __repr__(self) -> str:
        return f"NativeLayerBinding(pool={self.pool!r}, host_layer={self.host_layer})"


def _as_binding(value, where: str) -> NativeLayerBinding:
    if isinstance(value, NativeLayerBinding):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return NativeLayerBinding(value[0], value[1])
    if isinstance(value, Mapping):
        pool = value.get("pool")
        host_layer = value.get("host_layer", value.get("layer"))
        if pool is not None and host_layer is not None:
            return NativeLayerBinding(pool, host_layer)
    if hasattr(value, "pool") and hasattr(value, "host_layer"):
        return NativeLayerBinding(value.pool, value.host_layer)
    raise ValueError(
        f"{where}: binding must be NativeLayerBinding or (pool, host_layer)"
    )


def normalize_bindings(bindings) -> dict:
    """Normalize explicit bindings to ``{(layer, component): binding}``."""
    if bindings is None:
        return {}
    if not isinstance(bindings, Mapping):
        raise ValueError("bindings must be a mapping")
    out = {}
    for key, value in bindings.items():
        if isinstance(key, tuple) and len(key) == 2:
            layer, comp = key
            if not _is_int(layer) or not isinstance(comp, str):
                raise ValueError(f"bad binding key {key!r}")
            where = f"layer {layer} component {comp}"
            out[(int(layer), comp)] = _as_binding(value, where)
        elif _is_int(key):
            if not isinstance(value, Mapping):
                raise ValueError(f"layer {key}: bindings must map component to binding")
            for comp, binding in value.items():
                if not isinstance(comp, str):
                    raise ValueError(f"bad component key {comp!r}")
                where = f"layer {key} component {comp}"
                out[(int(key), comp)] = _as_binding(binding, where)
        else:
            raise ValueError(
                "bindings keys must be (layer, component) pairs or layer ids"
            )
    return out


class _Selection:
    __slots__ = ("rows", "unique_rows", "device_rows")

    def __init__(self, rows, unique_rows, device_rows):
        self.rows = rows
        self.unique_rows = unique_rows
        self.device_rows = device_rows


class _PoolState:
    __slots__ = (
        "pool",
        "table",
        "lens",
        "req_pool_idx",
        "capacity",
        "page_size",
        "host_for_row",
        "released",
    )

    def __init__(self, pool, capacity: int, page_size: int, req_pool_idx: int):
        self.pool = pool
        # External request identity; the native table uses the private row 0.
        self.req_pool_idx = req_pool_idx
        self.capacity = capacity
        self.page_size = page_size
        self.table = torch.full((1, capacity * page_size), -1, dtype=torch.int64)
        self.lens = torch.zeros(1, dtype=torch.int64)
        self.host_for_row = {}
        self.released = False


class _FactoryGroup:
    __slots__ = ("key", "pool", "state", "bindings", "item_bytes")

    def __init__(self, key, pool, state, bindings, item_bytes):
        self.key = key
        self.pool = pool
        self.state = state
        self.bindings = bindings
        self.item_bytes = item_bytes


class _ComponentAction:
    __slots__ = (
        "pool",
        "host_layer",
        "host_rows",
        "host_rows_cpu",
        "device_rows",
        "dtype",
        "shape",
        "source",
        "source_override",
    )

    def __init__(
        self,
        pool,
        host_layer,
        host_rows,
        host_rows_cpu,
        device_rows,
        dtype,
        shape,
        source,
        source_override,
    ):
        self.pool = pool
        self.host_layer = host_layer
        self.host_rows = host_rows
        self.host_rows_cpu = host_rows_cpu
        self.device_rows = device_rows
        self.dtype = dtype
        self.shape = shape
        self.source = source
        self.source_override = source_override


class LayerwiseHostOwner:
    """Per-request owner of native pool rows and explicit/factory bindings."""

    def __init__(self, device, bindings=None, *, max_rows=None, req_pool_idx=0):
        self._device = device
        if max_rows is not None:
            if not _is_int(max_rows) or max_rows <= 0:
                raise ValueError(f"max_rows must be a positive int, got {max_rows!r}")
        if not _is_int(req_pool_idx) or req_pool_idx < 0:
            raise ValueError(
                f"req_pool_idx must be a non-negative int, got {req_pool_idx!r}"
            )
        self._max_rows = max_rows
        self._req_pool_idx = int(req_pool_idx)
        self._explicit_mode = bindings is not None
        self._explicit = normalize_bindings(bindings)
        self._active = {}
        self._factory_groups = {}
        self._pool_states = {}
        self._closed = False
        self._sources = {}
        self._host_claims = {}

    def _state_for(self, pool) -> _PoolState:
        key = id(pool)
        state = self._pool_states.get(key)
        if state is None:
            _item_bytes, num_host_pages, _layer_num, page_size = _native_pool_geometry(
                pool, "native host pool"
            )
            state = _PoolState(pool, num_host_pages, page_size, self._req_pool_idx)
            self._pool_states[key] = state
            self._sources[key] = pool
        return state

    @staticmethod
    def _base_rows(plan, explicit_max):
        if explicit_max is not None:
            return explicit_max
        for comps in plan.values():
            for comp in comps:
                if comp in ("swa", "kv"):
                    return DEFAULT_DEEPSEEK_PAGES
        return DEFAULT_QWEN_ROWS

    @staticmethod
    def _resolve_selections(plan):
        selections = {}
        by_identity = {}
        for layer, comps in plan.items():
            for comp, entry in comps.items():
                _src, idx, _shape, _dtype = entry
                key = id(idx)
                selection = by_identity.get(key)
                if selection is None:
                    if idx.numel() == 1:
                        # Owned int64 snapshot via D2D clone first; avoids H2D
                        # copy on single-row decode steps without aliasing the
                        # caller.  Read the row from that snapshot rather than
                        # idx so a mutation at the item() boundary cannot
                        # desync rows from device_rows.
                        device_rows = (
                            idx.detach().clone()
                            if idx.dtype == torch.int64
                            else idx.detach().to(dtype=torch.int64).clone()
                        )
                        rows = (int(device_rows.item()),)
                        unique_rows = rows
                    else:
                        cpu = idx.detach().to(device="cpu", dtype=torch.int64)
                        rows = tuple(int(value) for value in cpu.tolist())
                        if not rows:
                            raise ValueError(
                                f"layer {layer} component {comp}: empty row selection"
                            )
                        unique_rows = tuple(dict.fromkeys(rows))
                        # Owned int64 snapshot from the validated CPU tuple; never an
                        # alias of the caller's (possibly mutated) index tensor.
                        device_rows = torch.tensor(
                            unique_rows, dtype=torch.int64, device=idx.device
                        )
                    selection = _Selection(rows, unique_rows, device_rows)
                    by_identity[key] = selection
                selections[(layer, comp)] = selection
        return selections

    def _check_source_rows(self, layer, comp, src, selection):
        count = int(src.shape[0])
        low, high = min(selection.rows), max(selection.rows)
        if low < 0 or high >= count:
            raise ValueError(
                f"layer {layer} component {comp}: row selection out of bounds "
                f"for source with {count} rows (got [{low}, {high}])"
            )

    def _validate_bound_device_buffer(
        self, pool, host_layer, item_bytes, source, where, *, require_source_ptr
    ):
        device_layer = pool.device_buffers[host_layer]
        if (
            not torch.is_tensor(device_layer)
            or device_layer.dtype != torch.uint8
            or device_layer.dim() != 2
            or device_layer.shape[0] != source.shape[0]
            or device_layer.shape[1] != item_bytes
            or device_layer.device != source.device
            or not device_layer.is_contiguous()
            or device_layer.data_ptr() % _ALIGNMENT != 0
        ):
            raise ValueError(
                f"{where}: stale binding for host layer {host_layer}: native "
                "device buffer layout does not match the plan source"
            )
        if require_source_ptr and device_layer.data_ptr() != source.data_ptr():
            raise ValueError(
                f"{where}: stale binding for host layer {host_layer}: bound "
                "device buffer is not the plan source "
                f"({device_layer.data_ptr()} != {source.data_ptr()})"
            )

    def _bind_explicit(
        self,
        layer,
        comp,
        src,
        row_bytes,
        layout_sig,
        selection,
        provided_keys,
    ):
        key = (layer, comp)
        where = f"layer {layer} component {comp}"
        binding = self._explicit.get(key)
        if binding is None:
            raise ValueError(
                f"{where}: missing binding; explicit native host-layer "
                "bindings must cover every plan component (stale binding)"
            )
        pool = binding.pool
        host_layer = binding.host_layer
        item_bytes, _capacity, layer_num, _page_size = _native_pool_geometry(
            pool, where
        )
        if host_layer < 0 or host_layer >= layer_num:
            raise ValueError(
                f"{where}: stale binding host layer {host_layer} out of range "
                f"for {layer_num} native layers"
            )
        if row_bytes != item_bytes:
            raise ValueError(
                f"{where}: stale binding row width {row_bytes} does not match "
                f"native item_bytes {item_bytes}"
            )
        previous = self._active.get(key)
        if previous is not None and previous["layout"] != layout_sig:
            same_binding = (
                previous["pool"] is pool and previous["host_layer"] == host_layer
            )
            if same_binding or key not in provided_keys:
                raise ValueError(
                    f"{where}: stale binding for changed source shape/stride; "
                    "supply a new binding for the new layout"
                )
        self._validate_bound_device_buffer(
            pool, host_layer, item_bytes, src, where, require_source_ptr=True
        )
        slot_key = (id(pool), host_layer)
        claim = self._host_claims.get(slot_key)
        if claim is not None and claim != key:
            raise ValueError(
                f"{where}: host layer {host_layer} is already bound to "
                f"layer {claim[0]} component {claim[1]}; different source "
                "layers cannot alias one external host buffer"
            )
        self._host_claims[slot_key] = key
        self._state_for(pool)
        self._active[key] = {
            "pool": pool,
            "host_layer": host_layer,
            "layout": layout_sig,
            "row_bytes": row_bytes,
        }
        return pool, host_layer

    def _factory_pool_for(self, key, comp, src, row_bytes, layer):
        groups = self._factory_groups.setdefault(key, [])
        where = f"layer {layer} component {comp}"
        for group in groups:
            host_layer = group.bindings.get(layer)
            if host_layer is None:
                continue
            _item_bytes, _capacity, layer_num, _page_size = _native_pool_geometry(
                group.pool, where
            )
            if host_layer >= layer_num:
                raise ValueError(f"{where}: stale factory binding")
            self._validate_bound_device_buffer(
                group.pool,
                host_layer,
                row_bytes,
                src,
                where,
                require_source_ptr=False,
            )
            return group.pool, host_layer
        return None

    def _create_factory_group(self, key, comp, row_bytes, base_rows, entries):
        layers = sorted({entry["layer"] for entry in entries})
        ordered = []
        for layer in layers:
            items = [entry for entry in entries if entry["layer"] == layer]
            if len(items) != 1:
                raise ValueError(
                    f"layer {layer} component {comp}: duplicate factory binding"
                )
            ordered.append(items[0])
        first_rows = set()
        for entry in ordered:
            first_rows.update(entry["selection"].unique_rows)
        capacity = int(base_rows)
        if len(first_rows) > capacity:
            raise RuntimeError(
                f"layer {layers[0]} component {comp}: first step needs "
                f"{len(first_rows)} native host rows but the explicit row bound "
                f"is {capacity}"
            )
        device_pool = DeepSeekV4PagedHostPool(
            pool_name=f"kv_host_mirror_{comp}",
            device_buffers=[entry["row_view"] for entry in ordered],
            item_bytes=row_bytes,
            num_host_pages=capacity,
            slot_page_size=1,
            layout="layer_first",
            page_aligned_only=True,
        )
        state = self._state_for(device_pool)
        bindings = {entry["layer"]: host for host, entry in enumerate(ordered)}
        group = _FactoryGroup(key, device_pool, state, bindings, row_bytes)
        self._factory_groups.setdefault(key, []).append(group)
        return group

    @staticmethod
    def _allocate_host_rows(state, new_rows):
        """Reserve whole native pages and map each source row to a page row."""
        pool = state.pool
        name = getattr(pool, "pool_name", "native host pool")
        page_size = state.page_size
        count = len(new_rows)
        start_pos = int(state.lens[0])
        slots = pool.alloc_paged_token_slots(
            state.table, state.lens, 0, start_pos, count * page_size
        ).tolist()
        if len(slots) != count * page_size:
            raise RuntimeError(
                f"{name}: alloc_paged_token_slots returned {len(slots)} token "
                f"slots for {count} pages"
            )
        physical_rows = []
        for index in range(count):
            group = [
                int(slot) for slot in slots[index * page_size : (index + 1) * page_size]
            ]
            first = group[0]
            if (
                first < 0
                or first % page_size != 0
                or group != list(range(first, first + page_size))
            ):
                raise RuntimeError(
                    f"{name}: alloc_paged_token_slots returned a misaligned or "
                    f"non-contiguous page slot group {group!r}"
                )
            row = first // page_size
            if row < 0 or row >= state.capacity:
                raise RuntimeError(
                    f"{name}: alloc_paged_token_slots returned an invalid "
                    f"physical host row {row}"
                )
            physical_rows.append(row)
        for row, slot in zip(new_rows, physical_rows):
            state.host_for_row[int(row)] = int(slot)
        return physical_rows

    def prepare(self, plan, bindings=None):
        """Bind a plan and reserve native host rows outside timed layers."""
        if self._closed:
            raise RuntimeError("LayerwiseHostOwner is closed")
        provided = {}
        if bindings is not None:
            if not self._explicit_mode:
                raise ValueError(
                    "cannot mix factory-created native pools with explicit bindings"
                )
            provided = normalize_bindings(bindings)
            self._explicit.update(provided)
        if not isinstance(plan, Mapping) or not plan:
            raise ValueError("plan must be a non-empty mapping")

        selections = self._resolve_selections(plan)
        entries_by_key = {}
        entries = []
        for layer, comps in plan.items():
            for comp, entry in comps.items():
                src, idx, shape, dtype = entry
                selection = selections[(layer, comp)]
                self._check_source_rows(layer, comp, src, selection)
                where = f"layer {layer} component {comp}"
                # Reuse the previous zero-copy byte view only while both its
                # storage and the complete source layout are unchanged.
                prior = self._active.get((layer, comp))
                cached_view = prior.get("row_view") if prior else None
                prior_reusable = (
                    cached_view is not None
                    and src.data_ptr() == cached_view.data_ptr()
                    and _layout_matches(src, prior["layout"])
                )
                if prior_reusable:
                    row_view = cached_view
                    row_bytes = prior["row_bytes"]
                    layout_sig = prior["layout"]
                else:
                    row_view, row_bytes = _device_row_view(src, where)
                    layout_sig = _layout_signature(src, row_bytes)
                item = {
                    "layer": layer,
                    "comp": comp,
                    "src": src,
                    "idx": idx,
                    "shape": shape,
                    "dtype": dtype,
                    "selection": selection,
                    "row_view": row_view,
                    "row_bytes": row_bytes,
                    "layout": layout_sig,
                    "where": where,
                    "prior": prior if prior_reusable else None,
                }
                entries.append(item)

        active = {}
        if self._explicit_mode:
            for item in entries:
                layer, comp = item["layer"], item["comp"]
                pool, host_layer = self._bind_explicit(
                    layer,
                    comp,
                    item["src"],
                    item["row_bytes"],
                    item["layout"],
                    item["selection"],
                    set(provided),
                )
                active[(layer, comp)] = (pool, host_layer)
        else:
            base_rows = self._base_rows(plan, self._max_rows)
            for item in entries:
                prior = item["prior"]
                if prior is not None:
                    pool = prior["pool"]
                    host_layer = prior["host_layer"]
                    if (
                        host_layer < len(pool.device_buffers)
                        and pool.device_buffers[host_layer].shape
                        == (item["src"].shape[0], item["row_bytes"])
                    ):
                        active[(item["layer"], item["comp"])] = (pool, host_layer)
                        continue
                key = (item["comp"], item["layout"])
                entries_by_key.setdefault(key, []).append(item)
            for key, group_entries in entries_by_key.items():
                comp = key[0]
                pending = []
                for item in group_entries:
                    found = self._factory_pool_for(
                        key,
                        comp,
                        item["src"],
                        item["row_bytes"],
                        item["layer"],
                    )
                    if found is None:
                        pending.append(item)
                    else:
                        active[(item["layer"], comp)] = found
                if pending:
                    group = self._create_factory_group(
                        key,
                        comp,
                        pending[0]["row_bytes"],
                        base_rows,
                        pending,
                    )
                    for item in pending:
                        active[(item["layer"], comp)] = (
                            group.pool,
                            group.bindings[item["layer"]],
                        )

        # Precompute every pool's unseen device rows and validate capacity
        # before any native allocation so a rejection leaves the pools clean.
        pool_new_rows = {}
        checked_selections = set()
        for item in entries:
            layer, comp = item["layer"], item["comp"]
            pool, _host_layer = active[(layer, comp)]
            # Layers of a native pool often share the entire prompt selection.
            selection_key = (id(pool), id(item["selection"]))
            if selection_key in checked_selections:
                continue
            checked_selections.add(selection_key)
            state = self._state_for(pool)
            new_rows = pool_new_rows.setdefault(id(pool), [])
            seen = state.host_for_row
            existing_new = set(new_rows)
            for row in item["selection"].unique_rows:
                if row not in seen and row not in existing_new:
                    existing_new.add(row)
                    new_rows.append(row)
        planned = []
        for pool_id, new_rows in pool_new_rows.items():
            state = self._pool_states[pool_id]
            if not new_rows:
                continue
            pool = state.pool
            name = getattr(pool, "pool_name", "native host pool")
            if (
                self._max_rows is not None
                and len(state.host_for_row) + len(new_rows) > self._max_rows
            ):
                raise RuntimeError(
                    f"{name}: native host row capacity exceeded "
                    f"({len(state.host_for_row) + len(new_rows)} rows but "
                    f"max_rows is {self._max_rows})"
                )
            start_pos = int(state.lens[0])
            new_tokens = len(new_rows) * state.page_size
            capacity_tokens = state.capacity * state.page_size
            if start_pos + new_tokens > capacity_tokens:
                raise RuntimeError(
                    f"{name}: native host row capacity exceeded "
                    f"(need {start_pos + new_tokens} of {capacity_tokens} tokens)"
                )
            available = getattr(pool, "available_size", None)
            free = available() if callable(available) else None
            if free is not None and new_tokens > free:
                raise RuntimeError(
                    f"{name}: native host row capacity exceeded ({new_tokens} "
                    f"new tokens but only {free} free)"
                )
            planned.append((state, new_rows))
        for state, new_rows in planned:
            self._allocate_host_rows(state, new_rows)

        actions = {}
        host_tensor_cache = {}
        # Separate K/V pools can map one decode slot to the same host row.
        # Scope the immutable index snapshot to this step and this selection.
        single_row_indices = {}
        for item in entries:
            layer, comp = item["layer"], item["comp"]
            pool, host_layer = active[(layer, comp)]
            state = self._state_for(pool)
            selection = item["selection"]
            cache_key = (id(pool), id(selection))
            cached = host_tensor_cache.get(cache_key)
            if cached is None:
                # Typed reads follow the full ordered selection (duplicates
                # included); the native copy only writes each unique row once.
                host_rows_cpu = tuple(
                    int(state.host_for_row[row]) for row in selection.rows
                )
                unique_host_rows = tuple(
                    int(state.host_for_row[row]) for row in selection.unique_rows
                )
                single = len(unique_host_rows) == 1
                row_key = (id(selection), unique_host_rows)
                host_rows = single_row_indices.get(row_key) if single else None
                if host_rows is None:
                    host_rows = torch.tensor(
                        unique_host_rows, dtype=torch.int64, device=self._device
                    )
                    if single:
                        single_row_indices[row_key] = host_rows
                cached = (host_rows_cpu, host_rows)
                host_tensor_cache[cache_key] = cached
            host_rows_cpu, host_rows = cached
            action = _ComponentAction(
                pool,
                host_layer,
                host_rows,
                host_rows_cpu,
                selection.device_rows,
                item["dtype"],
                tuple(item["shape"]),
                item["src"],
                None if self._explicit_mode else item["row_view"],
            )
            actions.setdefault(layer, {})[comp] = action
            self._active[(layer, comp)] = {
                "pool": pool,
                "host_layer": host_layer,
                "layout": item["layout"],
                "row_bytes": item["row_bytes"],
                "row_view": action.source_override,
            }
        return actions

    def close(self):
        """Release every native reservation exactly once (caller drained GPU)."""
        if self._closed:
            return
        for state in list(self._pool_states.values()):
            if state.released:
                continue
            state.pool.release_paged_token_slots(state.table, state.lens, 0)
            state.released = True
        # Unregister CUDA host pages only for pools this owner created. Each
        # group is dropped as soon as its pool is destroyed so a failed close
        # can be retried without destroying an already-destroyed pool. Pools
        # injected through explicit bindings are never destroyed here.
        for key in list(self._factory_groups):
            groups = self._factory_groups[key]
            while groups:
                destroy = getattr(groups[0].pool, "destroy", None)
                if callable(destroy):
                    destroy()
                groups.pop(0)
            del self._factory_groups[key]
        self._pool_states.clear()
        self._sources.clear()
        self._host_claims.clear()
        self._active.clear()
        self._explicit.clear()
        self._closed = True
