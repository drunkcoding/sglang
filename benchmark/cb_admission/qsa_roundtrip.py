"""CPU tensor fault injection through the PD cpu_tensor backup path."""

from array import array
from types import SimpleNamespace

import torch
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.common import backup_kv_cache, restore_kv_cache
from sglang.srt.mem_cache.memory_pool import MambaPool, MHATokenToKVPool
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler


def main():
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    pool = object.__new__(QSATokenToKVPool)
    pool.page_size = 8
    pool.qsa_compress_ratio = 4
    pool.qsa_num_request_slots = 4
    pool.full_attention_layer_id_mapping = {0: 0}
    full = pool.full_kv_pool = object.__new__(MHATokenToKVPool)
    full.use_hnd = False
    full.layer_num = 1
    full.cpu_offloading_chunk_size = 5

    def val(n):
        return torch.arange(1, n + 1, dtype=torch.bfloat16).reshape(n, 1, 1)

    full.k_buffer = [val(40)]
    full.v_buffer = [val(40) + 50]
    pool.qsa_compressed_k_buffer_pool = [val(10)]
    pool.qsa_key_state_buffer_pool = [val(16)]
    pool.qsa_rope_position_buffer = torch.arange(1, 49).reshape(16, 3)
    m = pool.mamba_pool = object.__new__(MambaPool)
    m._slot_siblings = []
    m.mamba_cache = SimpleNamespace(
        conv=[val(4).view(1, 4, 1)], temporal=val(4).view(1, 4, 1) + 100
    )
    pool._mamba_translate = lambda ids: ids
    alloc = object.__new__(PagedTokenToKVPoolAllocator)
    alloc._kvcache = pool
    alloc.state = None
    alloc.page_size = 8
    req = Req("sample", "", array("q", range(9)), SamplingParams(max_new_tokens=12))
    req.output_ids.extend([1, 2, 3])
    req.kv.req_pool_idx = 1
    req.kv.mamba_pool_idx = torch.tensor([1])
    table = SimpleNamespace(req_to_token=torch.zeros((4, 16), dtype=torch.int64))
    table.req_to_token[1, :11] = torch.arange(8, 19)
    table.req_to_token[2, :11] = torch.arange(24, 35)
    parts = {
        "full_K": (full.k_buffer[0], 8, 24, 11),
        "full_V": (full.v_buffer[0], 8, 24, 11),
        "mamba_conv": (m.mamba_cache.conv[0][0], 1, 2, 1),
        "mamba_temporal": (m.mamba_cache.temporal[0], 1, 2, 1),
        "compressed_K": (pool.qsa_compressed_k_buffer_pool[0], 2, 6, 2),
        "pending_K": (pool.qsa_key_state_buffer_pool[0], 4, 8, 3),
        "pending_RoPE": (pool.qsa_rope_position_buffer, 4, 8, 3),
    }
    before = {
        name: t[src : src + n].clone() for name, (t, src, dst, n) in parts.items()
    }
    print(
        "CPU copy implementations:",
        pool.get_cpu_copy.__qualname__,
        pool.load_cpu_copy.__qualname__,
    )
    print(
        "Committed KV slots:",
        req.seqlen - 1,
        "compression ratio",
        pool.qsa_compress_ratio,
    )
    ok = backup_kv_cache(req, None, table, alloc, "cpu_tensor")
    print("backup accepted:", ok)
    if not ok:
        raise RuntimeError("Backup refused")
    for t, src, dst, n in parts.values():
        t[src : src + n].fill_(-1)
        t[dst : dst + n].fill_(-2)
    req.kv.req_pool_idx = 2
    req.kv.mamba_pool_idx = torch.tensor([2])
    restore_kv_cache(req, None, table, alloc, "cpu_tensor")
    print("backup released:", req.kv.retraction_backup is None)
    failures = []
    for name, (t, src, dst, n) in parts.items():
        actual = t[dst : dst + n]
        matched = (actual == before[name]).sum().item()
        print(name, matched, "/", actual.numel(), "elements matched")
        if matched != actual.numel():
            failures.append(name)
    if failures:
        raise RuntimeError(f"State not restored: {failures}")


if __name__ == "__main__":
    main()
