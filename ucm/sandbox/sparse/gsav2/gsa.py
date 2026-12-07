import copy
import enum
import hashlib
import inspect
import math
import os
import pathlib
import pickle
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from functools import cache, wraps
from itertools import accumulate
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import yaml
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.distributed.parallel_state import get_world_group
from vllm.forward_context import (
    ForwardContext,
)
from vllm.utils.torch_utils import make_tensor_with_pad
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request, RequestStatus

if hasattr(torch, "npu") and torch.npu.is_available():
    # Ascend-only imports are delayed so that importing this module on
    # CUDA/CPU hosts does not raise ModuleNotFoundError.
    import torch_npu
    from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim
    from vllm_ascend.cpu_binding import CpuAlloc, DeviceInfo
    from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type
else:
    # Non-Ascend platform: GSA is Ascend-only and must not be selected.
    torch_npu = None
    get_sfa_qsfa_packed_head_dim = None
    CpuAlloc = None
    AscendDeviceType = None
    DeviceInfo = None
    get_ascend_device_type = None

# 新增类的import
from ucm.integration.vllm.ucm_connector import RequestHasher, build_kv_hash_meta
from ucm.logger import init_logger
from ucm.sandbox.sparse.gsav2.gsa_log import GSALogger, Logger
from ucm.sandbox.sparse.gsav2.gsa_shared_memory import (
    SharedBlockTable,
    SharedTensorManager,
    SharedTensorVersion,
)
from ucm.sandbox.sparse.gsav2.prefetch import gsa_prefetch
from ucm.sandbox.sparse.gsav2.prefetch.prefetch_engine import (
    GSAPrefetchBase,
    SequenceStage,
)
from ucm.sandbox.sparse.gsav2.time_cal import time_us
from ucm.sparse.base import (
    INVALID_SLOT,
    UcmSparseBase,
    UcmSparseMetadata,
    UcmSparseRole,
)
from ucm.sparse.utils import (
    DEFAULT_TOPK_LEN,
    GSA_SPARSE_LEN,
    INDEXER_OFFLOAD_BLOCKS,
    INDEXER_PREFETCH_RATIO,
    INDEXER_PREFETCH_TOKENS,
    INDEXER_SPARSE_RATE,
    INIT_LOCAL_WINDOWS,
    IS_INDEXER_OFFLOAD,
    IS_OPEN_GSA,
    IS_PERFORMANCE_LOG,
    IS_SHARED_MEMCPY,
    KVCACHE_BUFFER_SIZE,
    LOCAL_WINDOWS_LEN,
    MAX_INDEXER_BLOCK_NUM,
    MAX_SLOTS_BLOCK_NUM,
    PREFETCH_SPACE,
    PREFETCH_THREAD_NUM,
    SPA_TOKENS_LEN,
    STREAM_NUM,
    VLLM_ASCEND_VERSION,
    WARMUP_TOPK_LEN,
    DSAInputStruct,
    TopkIndices,
    bind_thread_memory_policy,
    get_shm_prefix,
    init_indexer_layer_map,
)

# GSA v2-specific threshold, kept in the sandbox instead of ucm.sparse.utils
# (whose legacy default is 8400). Configurable via env var.
SEG_PREFILL_THRESHOLD = int(os.environ.get("UCM_GSA_SEG_PREFILL_THRESHOLD", "32768"))
IS_SCHED_COLLECT = os.environ.get("UCM_GSA_SCHED_COLLECT", "0") == "1"
IS_SCHED_PREFETCH_STATUS = os.environ.get("UCM_GSA_SCHED_PREFETCH_STATUS", "1") == "1"
IS_ASYNC_PREFETCH_STATUS = os.environ.get("UCM_GSA_ASYNC_PREFETCH_STATUS", "1") == "1"
IS_LAST_CHUNK_BATCH= os.environ.get("UCM_GSA_LAST_CHUNK_BATCH", "1") == "1"
IS_SCHED_INDEXER_SLOTS= os.environ.get("UCM_GSA_SCHED_INDEXER_SLOTS", "1") == "1"
IS_REUSE_BLOCK_HASHES= os.environ.get("UCM_GSA_REUSE_BLOCK_HASHES", "1") == "1"

logger = init_logger(__name__)

UCM_LOOKUP_MAX_RETRY = 10000
UCM_LOOKUP_TIME_SPACE = 0.001


ReqType = Union[str, int]


class GSABlockTable:
    def __init__(self, shape, input_type):
        self.cpu = torch.zeros(
            shape, dtype=input_type, device="cpu", pin_memory=True
        ).contiguous()
        self.np = self.cpu.numpy()
        self.len = 0


class GSASharedCPUPool:
    def __init__(self, num_slots):
        self.free_slots = set(range(1, num_slots))
        self.allocated = set()

    def allocate(self, num_new_slots):
        # 异常处理
        assert (
            len(self.free_slots) >= num_new_slots
        ), f"Not enough free slots {len(self.free_slots)} {num_new_slots}"
        allocated = list(self.free_slots)[:num_new_slots]
        self.free_slots.difference_update(allocated)
        self.allocated.update(allocated)
        return allocated

    def reserve(self, slots):
        self.free_slots.difference_update(slots)
        self.allocated.update(slots)

    def free(self, slots):
        self.free_slots.update(slots)
        self.allocated.difference_update(slots)

    def get_free_num(self):
        return len(self.free_slots)


class GSAReqBlockTable:
    def __init__(self, shape):
        self.cpu = torch.zeros(
            shape, dtype=torch.int32, device="cpu", pin_memory=True
        ).contiguous()
        self.np = self.cpu.numpy()
        self.ptr = self.cpu.data_ptr()


class GSAHashRequest:
    def __init__(self, token_ids):
        self.all_token_ids = token_ids

        # v0.8.0 RequestHasher 会检查这些字段
        self.mm_features = None
        self.lora_request = None
        self.cache_salt = None
        self.prompt_embeds = None


class GSAReqStat:
    def __init__(
        self, req_id, vllm_config: VllmConfig, topk_layer_num, sched_only=False
    ) -> None:
        # baseline info
        self.req_id = req_id
        self.blocks = []
        self.num_computed_tokens = 0
        self.num_scheduled_tokens = 0  # mtp时候 decode阶段 num_scheduled_tokens的值是4
        self.num_prompt_tokens = 0
        self.num_output_tokens = 0
        self.original_prompt_tokens = 0  # P
        self.non_ucm_block_count = 0  # ceil(S/B)
        self.req_dump_blocks = []
        self.index_in_batch = 0
        self.slab_host_slot = []
        self.rank = vllm_config.parallel_config.rank
        self.block_size = vllm_config.cache_config.block_size
        self.topk_layer_num = topk_layer_num
        self.layer_num = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        self.original_prompt_block_len = -1  # 未初始化值为-1
        self.sched_only = sched_only
        if sched_only:
            self.is_gsa_init = False
        else:
            self._init_topk_state()
        #### indexer offload
        self.new_block_id = None
        self.add_blocks_len = 0
        self.indexer_slab_host_slot = []
        self.slot_mapping_cal_len = 0
        self._vllm_config = vllm_config
        self.block_hashes = None
        self.use_mla = vllm_config.model_config.use_mla

        # PD 混合：kv_transfer_config 为 None，或同时为 consumer 与 producer；
        # PD 分离：仅 is_kv_consumer 为 True。
        kv_transfer_config = vllm_config.kv_transfer_config
        self.is_pd_mix = kv_transfer_config is None or (
            kv_transfer_config.is_kv_producer and kv_transfer_config.is_kv_consumer
        )
        if not sched_only:
            self.request_hasher = RequestHasher(build_kv_hash_meta(vllm_config, 0))

        if IS_INDEXER_OFFLOAD and not sched_only:
            self._init_indexer_tables()

    def _init_topk_state(self):
        """当前使用/预取使用的 Token table 与 topk 采样记录。"""
        self.use_tokens = GSAReqBlockTable((self.topk_layer_num, SPA_TOKENS_LEN))
        self.topk_buf_tmp = None
        self.prefetch_use_token = GSAReqBlockTable(
            (self.topk_layer_num, SPA_TOKENS_LEN)
        )
        self.last_step = 0
        self.prefetch_topk_step = 0
        self.last_prefetch_topk = None
        self.is_gsa_init = False

    def _init_indexer_tables(self):
        """indexer offload 所需的块表/掩码常驻 buffer 初始化。"""
        max_block_len = math.ceil(
            self._vllm_config.model_config.max_model_len / self.block_size
        )
        self.indexer_block_tables_cpu = torch.zeros(
            (self.layer_num, max_block_len), dtype=torch.int32
        )
        self.indexer_block_tables = self.indexer_block_tables_cpu.numpy()

        self.prefetch_indexer_block_tables_cpu = torch.zeros(
            (self.layer_num, max_block_len), dtype=torch.int32
        )
        self.prefetch_indexer_block_tables = (
            self.prefetch_indexer_block_tables_cpu.numpy()
        )

        self.indexer_topk_blocks_cpu = torch.zeros(
            (self.layer_num, max_block_len), dtype=torch.int32
        )
        self.indexer_topk_blocks = self.indexer_topk_blocks_cpu.numpy()

        self.include_mask = []
        self.exclude_mask = []

        self.prompt_block_len = 0
        self.prompt_sparse_len = 0
        self.is_indexer_init = False

    def step(self) -> int:
        return self.num_output_tokens

    def stage(self) -> SequenceStage:
        return (
            SequenceStage.DECODE
            if self.num_prompt_tokens <= self.num_computed_tokens
            else SequenceStage.PREFILL
        )

    def indexer_sparse_len(self):
        block_len = math.ceil(self.get_seq_len() / self.block_size)
        sparse_block = self.prompt_sparse_len + block_len - self.prompt_block_len
        return sparse_block

    def is_gsa(self) -> bool:
        return (
            self.num_prompt_tokens > SEG_PREFILL_THRESHOLD
            and self.stage() != SequenceStage.PREFILL
        )

    def is_last_chunk(self) -> bool:
        # PD 混合：prefill 最后一块；PD 分离：decode 节点请求刚到达尚无 output。
        if self.is_pd_mix:
            return (
                self.num_computed_tokens + self.num_scheduled_tokens
                == self.num_prompt_tokens
            )
        return self.num_output_tokens == 0

    def is_decode_only(self) -> bool:
        # 判断当前请求是否已进入稳态 decode 阶段（prefill 已完成）。
        # - PD 混合：stage() == DECODE，即 num_prompt_tokens <= num_computed_tokens。
        # - PD 分离：decode 节点上已生成至少 1 个 output token。
        if self.is_pd_mix:
            return self.stage() == SequenceStage.DECODE
        return self.num_output_tokens >= 1

    def get_seq_len(self) -> int:
        return self.num_computed_tokens + self.num_scheduled_tokens

    def validate_fixed_q(self, expected_q: int) -> None:
        """已初始化 GSA decode 请求必须由 scheduler 调度完整的固定 Q 行。"""
        if (
            expected_q == 1
            or not self.is_gsa_init
            or not self.is_gsa()
            or self.stage() != SequenceStage.DECODE
        ):
            return
        if self.num_scheduled_tokens != expected_q:
            raise RuntimeError(
                "GSA fixed-Q contract violated: "
                f"req={self.req_id} scheduled={self.num_scheduled_tokens} "
                f"expected={expected_q}"
            )

    def set_block_hashes(self, request):
        if self.block_hashes is not None:
            return
        block_hasher = self.request_hasher.make_request_block_hasher(self.block_size)
        self.block_hashes = block_hasher(request)

    def get_spase_len(self) -> int:
        if self.is_gsa():
            return self.num_output_tokens + GSA_SPARSE_LEN
        else:
            return self.num_computed_tokens

    def add_req_new(
        self,
        num_scheduled_tokens,
        add_req_state,
        index_in_batch,
        preempt_req_output_tokens,
        block_hashes=None,
    ) -> None:
        self.blocks = [x for x in add_req_state.block_ids[0]]
        self.index_in_batch = index_in_batch
        self.num_computed_tokens = add_req_state.num_computed_tokens
        self.num_scheduled_tokens = num_scheduled_tokens
        if self.req_id in preempt_req_output_tokens:
            self._apply_preempt_token_lens(add_req_state, preempt_req_output_tokens)
        else:
            self.num_prompt_tokens = len(add_req_state.prompt_token_ids)
            self.num_output_tokens = len(add_req_state.output_token_ids)
            self.original_prompt_tokens = self.num_prompt_tokens
            self.non_ucm_block_count = 1
        self.original_prompt_block_len = (
            self.original_prompt_tokens - 1
        ) // self.block_size

        if block_hashes is not None:
            self.block_hashes = list(block_hashes)
        else:
            hash_request = GSAHashRequest(add_req_state.prompt_token_ids)
            self.set_block_hashes(hash_request)

        if IS_INDEXER_OFFLOAD:
            self._calc_prompt_sparse_len()

    def _apply_preempt_token_lens(self, add_req_state, preempt_req_output_tokens):
        """抢占恢复：以 original prompt 为准重算 token/块计数。"""
        self.num_prompt_tokens = (
            len(add_req_state.prompt_token_ids) + preempt_req_output_tokens[self.req_id]
        )
        self.num_output_tokens = (
            len(add_req_state.output_token_ids) - preempt_req_output_tokens[self.req_id]
        )
        self.original_prompt_tokens = len(add_req_state.prompt_token_ids)
        self.non_ucm_block_count = (
            math.ceil(self.num_prompt_tokens / self.block_size)
            - (self.original_prompt_tokens - 1) // self.block_size
        )

    def _calc_prompt_sparse_len(self):
        """prompt 稀疏窗口长度：局部窗口保底 + 稀疏采样率外推。"""
        self.prompt_block_len = (self.num_prompt_tokens - 1) // self.block_size
        self.prompt_sparse_len = max(
            math.ceil(
                (self.prompt_block_len - LOCAL_WINDOWS_LEN - INIT_LOCAL_WINDOWS)
                * INDEXER_SPARSE_RATE
                + LOCAL_WINDOWS_LEN
                + INIT_LOCAL_WINDOWS
            ),
            INDEXER_OFFLOAD_BLOCKS,
        )
        self.init_mask()

    def update_req_state(
        self,
        num_scheduled_tokens,
        add_req_state,
        index_in_batch,
        preempt_req_output_tokens,
    ) -> None:
        self.num_computed_tokens = add_req_state.num_computed_tokens
        self.num_scheduled_tokens = num_scheduled_tokens
        if self.req_id in preempt_req_output_tokens:
            self.num_output_tokens = (
                len(add_req_state.output_token_ids)
                - preempt_req_output_tokens[self.req_id]
            )
        else:
            self.num_output_tokens = len(add_req_state.output_token_ids)
        self.index_in_batch = index_in_batch
        self.blocks = [x for x in add_req_state.block_ids[0]]

    def init_mask(self):
        if self.num_prompt_tokens <= INDEXER_PREFETCH_TOKENS:
            return
        self.include_mask = [False] * self.prompt_block_len
        self.include_mask[0] = True
        for i in range(1, INIT_LOCAL_WINDOWS + 1):
            self.include_mask[-1 * i] = True
        self.exclude_mask = [False] * self.prompt_block_len

    def get_indexer_sparse_len(self):
        if self.num_prompt_tokens <= INDEXER_PREFETCH_TOKENS:
            return self.get_seq_len()
        sparse_len = (self.prompt_block_len - self.prompt_sparse_len) * self.block_size
        return self.get_seq_len() - sparse_len


@cache
def compute_parent_block_hash(model_name, world_size, dtype, seed_rank=0) -> int:
    meta = f"{model_name}:{world_size}:{dtype}:{seed_rank}"
    meta_bytes = meta.encode("utf-8")
    h_seed = hashlib.md5(meta_bytes + b"UCM_HASH_SEED").digest()
    return int.from_bytes(h_seed, byteorder="big")


class GSAMetaData(UcmSparseMetadata):
    def __init__(self, vllm_config: VllmConfig, topk_layer_num):
        self.gsa_stats = {}
        self.block_size = vllm_config.cache_config.block_size
        self.device = vllm_config.device_config.device_type
        self.use_mla = vllm_config.model_config.use_mla
        self._vllm_config = vllm_config
        self.topk_layer_num = topk_layer_num

    def get_model_input(
        self,
        scheduler_output: SchedulerOutput,
        max_block_len,
        requests,
        input_batch,
        prefetch_engine,
        preempt_req_output_tokens,
        req_block_hashes=None,
    ) -> None:
        req_block_hashes = req_block_hashes or {}
        for _, req_id in enumerate(scheduler_output.scheduled_cached_reqs.req_ids):
            if req_id in scheduler_output.scheduled_cached_reqs.resumed_req_ids:
                self.gsa_stats[req_id] = GSAReqStat(
                    req_id, self._vllm_config, self.topk_layer_num
                )
                self.gsa_stats[req_id].add_req_new(
                    scheduler_output.num_scheduled_tokens[req_id],
                    requests[req_id],
                    input_batch.req_id_to_index[req_id],
                    preempt_req_output_tokens,
                    req_block_hashes.get(req_id),
                )
            else:
                # assert req_id in self.gsa_stats
                self.gsa_stats[req_id].update_req_state(
                    scheduler_output.num_scheduled_tokens[req_id],
                    requests[req_id],
                    input_batch.req_id_to_index[req_id],
                    preempt_req_output_tokens,
                )
        for new_req in scheduler_output.scheduled_new_reqs:
            if new_req.req_id in self.gsa_stats:
                del self.gsa_stats[new_req.req_id]
            self.gsa_stats[new_req.req_id] = GSAReqStat(
                new_req.req_id, self._vllm_config, self.topk_layer_num
            )
            self.gsa_stats[new_req.req_id].add_req_new(
                scheduler_output.num_scheduled_tokens[new_req.req_id],
                requests[new_req.req_id],
                input_batch.req_id_to_index[new_req.req_id],
                preempt_req_output_tokens,
                req_block_hashes.get(new_req.req_id),
            )
        return self.trans_input_tensor(scheduler_output)

    def trans_input_tensor(self, scheduler_output: SchedulerOutput):
        model_input = {}
        batch_size = len(scheduler_output.num_scheduled_tokens.items())
        query_locals = [0] * (batch_size + 1)
        for req_id, _ in scheduler_output.num_scheduled_tokens.items():
            req_in_batch = self.gsa_stats[req_id].index_in_batch
            query_locals[req_in_batch + 1] = scheduler_output.num_scheduled_tokens[
                req_id
            ]
        query_locals = list(accumulate(query_locals))
        model_input["query_locals"] = query_locals
        return model_input


class GSAV2(UcmSparseBase):
    def __init__(self, vllm_config: VllmConfig, role: UcmSparseRole):
        super().__init__(vllm_config, role)
        self._init_basic_config(vllm_config)
        self._init_sparse_c8_config(vllm_config)
        self._init_runtime_state()
        self._init_speculative_config(vllm_config)
        self._init_slots_num_manager(role)
        if role == UcmSparseRole.SCHEDULER and IS_OPEN_GSA and self.is_decode_node:
            self._init_scheduler_state()
        if role == UcmSparseRole.WORKER and IS_OPEN_GSA and self.is_decode_node:
            self._init_worker_shared_tables()
            self._init_worker_logger_and_pools(vllm_config)
            self._init_worker_indexer_state(vllm_config)
            self._init_prefetch_buffers(vllm_config)

    def _init_basic_config(self, vllm_config: VllmConfig):
        self.rank = vllm_config.parallel_config.rank
        self.device = vllm_config.device_config.device_type
        self.head_size = vllm_config.model_config.get_head_size()
        self.use_mla = vllm_config.model_config.use_mla
        self.block_size = vllm_config.cache_config.block_size
        self.element_size = vllm_config.model_config.dtype.itemsize
        self.num_head = vllm_config.model_config.get_num_kv_heads(
            vllm_config.parallel_config
        )
        self.layer_num = vllm_config.model_config.get_num_layers(
            vllm_config.parallel_config
        )
        self.indexer_dtype = vllm_config.model_config.dtype
        self.max_bs = vllm_config.scheduler_config.max_num_seqs
        self.num_slots = MAX_SLOTS_BLOCK_NUM
        self.max_num_scheduled_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.max_model_len = vllm_config.model_config.max_model_len
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        self.is_decode_node = vllm_config.kv_transfer_config.is_kv_consumer

        (
            self.topk_layer_info,
            self.topk_layer_map,
            self.topk_layer_num
        ) = init_indexer_layer_map(vllm_config)

        # 服务级共享内存前缀
        self.shm_prefix = get_shm_prefix(
            getattr(vllm_config.kv_transfer_config, "engine_id", None)
        )
        if self.shm_prefix:
            logger.info("GSA shared memory prefix: %s", self.shm_prefix)

    def _init_sparse_c8_config(self, vllm_config: VllmConfig):
        additional_config = (
            vllm_config.additional_config
            if vllm_config.additional_config is not None
            else {}
        )

        if "enable_sparse_li_c8" in additional_config:
            self.enable_sparse_li_c8 = bool(
                additional_config.get("enable_sparse_li_c8", False)
            )
        else:
            _indexer_kv_dtype = getattr(
                getattr(vllm_config, "attention_config", None),
                "indexer_kv_dtype",
                "auto",
            )
            self.enable_sparse_li_c8 = _indexer_kv_dtype in ("fp8", "int8")

        if "enable_sparse_sfa_c8" in additional_config:
            self.enable_sparse_sfa_c8 = bool(
                additional_config.get("enable_sparse_sfa_c8", False)
            )
        else:
            _cache_dtype = getattr(
                getattr(vllm_config, "cache_config", None),
                "cache_dtype",
                None,
            )
            self.enable_sparse_sfa_c8 = _cache_dtype in ("fp8", "int8")

        is_a5 = get_ascend_device_type() == AscendDeviceType.A5
        if not self.enable_sparse_sfa_c8:
            self.dtype = vllm_config.model_config.dtype
        elif is_a5:
            from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype

            cache_dtype = getattr(vllm_config.cache_config, "cache_dtype", None)
            if cache_dtype in ("int8", "fp8", "fp8_e4m3", "mxfp8"):
                self.dtype = kv_cache_dtype_str_to_dtype(
                    cache_dtype, vllm_config.model_config
                )
            else:
                self.dtype = torch.float8_e4m3fn
            self.c8_k_scale_cache_dtype = torch.float32
        else:
            self.dtype = torch.int8
            self.c8_k_scale_cache_dtype = torch.float16
        # indexer(li) c8 cache dtype：与 vllm-ascend sfa_impl.c8_k_cache_dtype
        # 对齐（A5=fp8+fp32 scale，A2/A3=int8+fp16 scale）。独立于 sfa_c8 开关：
        # li_c8 开而 sfa_c8 关时 self.dtype 仍是模型 dtype，而 indexer cache /
        # q_li 已是量化 dtype。li_c8 关闭时回落模型 dtype。
        if self.enable_sparse_li_c8:
            if is_a5:
                self.li_c8_k_dtype = torch.float8_e4m3fn
                self.li_c8_scale_dtype = torch.float32
            else:
                self.li_c8_k_dtype = torch.int8
                self.li_c8_scale_dtype = torch.float16
        else:
            self.li_c8_k_dtype = self.indexer_dtype
            self.li_c8_scale_dtype = None
        self._update_c8_dtype(vllm_config)
        
    def _update_c8_dtype(self, vllm_config: VllmConfig):
        if self.enable_sparse_li_c8:
            try:
                from vllm_ascend.ascend_config import init_ascend_config
            except ImportError:
                init_ascend_config = None
            if init_ascend_config is None:
                return
            ascend_config = init_ascend_config(vllm_config)
            indexer_layers = sorted(set(init_indexer_layer_map(vllm_config)[0]))
            li_c8_layers = [
                layer_id
                for layer_id in indexer_layers
                if ascend_config.is_sparse_li_c8_layer(
                    f"model.layers.{layer_id}.self.attn"
                )
            ]
            if len(li_c8_layers) != len(indexer_layers):
                if IS_INDEXER_OFFLOAD:
                    logger.warning(
                        "GSA li_c8 disable: vllm-ascend applies li_c8 to only"
                        "%d/%d indexer layers, but GSA uses a single dtype for"
                        "all layers buffer.",
                        len(li_c8_layers),
                        len(indexer_layers)
                    )
                    self.enable_sparse_li_c8 = False
                    self.li_c8_k_dtype = self.indexer_dtype
                    self.li_c8_scale_dtype = None
                else:
                    logger.warning(
                        "GSA li_c8 disable: vllm-ascend applies li_c8 to only"
                        "%d/%d indexer layers; keep per-layer li_c8"
                        " (indexer offload disabled).",
                        len(li_c8_layers),
                        len(indexer_layers)
                    )

    def _init_runtime_state(self):
        self.gsa_metadata = None
        self.model_input = None
        self.gsa_stats = {}
        self.decode_index = []
        self.gsa_index = []
        self._buff_host_k = None
        self._buff_host_v = None
        self._buff_device_k = None
        self._buff_device_v = None
        self._load_index_host = None
        self._load_index_device = None
        self.preempt_req_output_tokens: Dict[ReqType, int] = {}
        self.is_share_memcpy = IS_SHARED_MEMCPY
        self.version = 0
        self.indexer_sparse_num_all = MAX_INDEXER_BLOCK_NUM
        self.has_prefill = False
        self.num_padding_reqs = 0
        self.num_actual_tokens = 0
        self.num_reqs_padded = 0
        self.alloc_block_sch = 0
        self._store_injected = False
        self._store_inject_retries = 0
        self._store_inject_max_retries = 5
        self._block_hash_injected_reqs = set()
        self.step_cost = 0
        self.ucm_task_id = {}
        self._sched_collect_meta = None
        self._async_prefetch_status = False
        self._mst_kv_check_enabled = (
            os.environ.get("UCM_GSA_KVCACHE_MST", "0") == "1"
        )
        self._mst_kv_snapshots = {}

    def _init_speculative_config(self, vllm_config: VllmConfig):
        self.num_spec_tokens = 1
        speculative_config = vllm_config.speculative_config
        if speculative_config:
            self.num_spec_tokens += speculative_config.num_speculative_tokens

        kv_transfer_config = vllm_config.kv_transfer_config
        self.is_pd_mix = kv_transfer_config is None or (
            kv_transfer_config.is_kv_producer and kv_transfer_config.is_kv_consumer
        )

    def _init_slots_num_manager(self, role: UcmSparseRole):
        if role == UcmSparseRole.SCHEDULER and IS_OPEN_GSA and self.is_decode_node:
            self.slots_num_manager = SharedTensorManager(
                self.shm_prefix + "gsa_glm52_slots_num_dp" + str(self.dp_rank), False
            )
        elif self.rank == 0 and self.is_decode_node:
            self.slots_num_manager = SharedTensorManager(
                self.shm_prefix + "gsa_glm52_slots_num_dp" + str(self.dp_rank),
                True,
                self.indexer_sparse_num_all,
                self.num_slots,
            )

    def _init_scheduler_state(self):
        self.indexer_cpu_shared_pool = GSASharedCPUPool(self.indexer_sparse_num_all)
        self._sched_indexer_slots: Dict[ReqType, List[int]] = {}
        self._sched_block_hashes: Dict[ReqType, List[bytes]] = {}
        self.prefetch_status_sm = None
        self._prefetch_sm_attach_tried = False

    def _ensure_prefetch_status_sm(self):
        if self.prefetch_status_sm is not None or self._prefetch_sm_attach_tried:
            return self.prefetch_status_sm
        self._prefetch_sm_attach_tried = True
        try:
            self.prefetch_status_sm = SharedTensorVersion(
                self.shm_prefix + "prefetch_glm52_status_dp" + str(self.dp_rank),
                rank=0,
                tp_size=self.tp_size,
                is_create_version=False,
                timeout=5,
            )
        except Exception as e:
            logger.warning("GSA scheduler attach prefetch_status_sm failed: %s", e)
            self.prefetch_status_sm = None
            self._prefetch_sm_attach_tried = False
        return self.prefetch_status_sm

    def _init_worker_shared_tables(self):
        if self.rank == 0:
            if IS_INDEXER_OFFLOAD:
                self.block_table_sm = SharedBlockTable(
                    self.shm_prefix + "gsa_glm52_slot_dp" + str(self.dp_rank), True
                )
            self.indexer_block_table_sm = SharedBlockTable(
                self.shm_prefix + "indexer_glm52_slot_dp" + str(self.dp_rank), True
            )
            self.prefetch_status_sm = SharedTensorVersion(
                self.shm_prefix + "prefetch_glm52_status_dp" + str(self.dp_rank),
                self.rank,
                self.tp_size,
                True,
            )
            if IS_ASYNC_PREFETCH_STATUS:
                np.frombuffer(
                    self.prefetch_status_sm.shm.buf, dtype=np.uint64
                )[: self.tp_size] = 1
        else:
            if IS_INDEXER_OFFLOAD:
                self.block_table_sm = SharedBlockTable(
                    self.shm_prefix + "gsa_glm52_slot_dp" + str(self.dp_rank), False
                )
            self.indexer_block_table_sm = SharedBlockTable(
                self.shm_prefix + "indexer_glm52_slot_dp" + str(self.dp_rank), False
            )
            self.prefetch_status_sm = SharedTensorVersion(
                self.shm_prefix + "prefetch_glm52_status_dp" + str(self.dp_rank),
                self.rank,
                self.tp_size,
                False,
            )
        self.ucm_prefetch_engine = gsa_prefetch.UCMKVPrefetch()

    def _init_worker_logger_and_pools(self, vllm_config: VllmConfig):
        self.local_rank = get_world_group().local_rank
        numa_node, cpu_to_bind = self.bind_cpus()

        # if cpu_to_bind:
        #     try:
        #         os.sched_setaffinity(0, set(cpu_to_bind))
        #         print(
        #             f"主线程已绑定到 NUMA Node {numa_node} 的 CPU："
        #             f"{sorted(set(cpu_to_bind))[:4]}..."
        #         )
        #     except Exception as e:
        #         print(f"主进程 NUMA CPU 绑定失败： {e}")

        log_type = os.getenv("GSA_LOG_TYPE", GSALogger.LOG_TYPE_NORMAL)
        self.log = GSALogger(
            log_dir="gsa_log/GLM/pyLog",
            dp_rank=self.dp_rank,
            tp_rank=self.rank,
            log_type=log_type,
            show_time=False,
        )
        self.gsa_preempt_shared_pool = GSASharedCPUPool(
            self.max_model_len // self.block_size * 2
        )
        if IS_INDEXER_OFFLOAD:
            self.gsa_cpu_shared_pool = GSASharedCPUPool(self.num_slots)
        self.prefetch_engine = GSAPrefetchBase(
            vllm_config, PREFETCH_THREAD_NUM, True, cpu_to_bind, self.topk_layer_map
        )
        hbm_evict_mode = int(os.getenv("GSA_HBM_EVICT_MODE", "0"))
        self.prefetch_engine.prefetch_engine_c.set_hbm_evict_mode(hbm_evict_mode)
        self.sfa_layer_win = [self.prefetch_engine.prefetch_engine_c.get_layer_window(i)
                              for i in range(self.layer_num)]
        self.log.info(
            f"[GSA] hbm evict mode={hbm_evict_mode}"
            f"({'decay/budget4096' if hbm_evict_mode == 1 else 'lru/uniform'})"
        )
        if IS_ASYNC_PREFETCH_STATUS and getattr(self, "prefetch_status_sm", None):
            try:
                ptr = torch.frombuffer(
                    self.prefetch_status_sm.shm.buf, dtype=torch.uint8
                ).data_ptr()
                self.prefetch_engine.prefetch_engine_c.set_prefetch_status_shm(
                    ptr, self.rank, self.tp_size
                )
                self._async_prefetch_status = True
            except Exception as e:
                logger.warning(
                    "GSA async prefetch status bind failed, fallback to step sync: %s", e
                )
        bind_thread_memory_policy(numa_node)

    def _init_worker_indexer_state(self, vllm_config: VllmConfig):
        self.select_block_index = DSAInputStruct(
            (vllm_config.scheduler_config.max_num_seqs), self.device, torch.int32
        )
        self.topk_indices_len = 2048
        self.kv_caches = [None] * self.layer_num
        self.indexer_scale = [None] * self.layer_num
        self.indexer_dim = 128
        self.indexer_scale_dim = 1
        self.is_prefetch_token = False
        self.prefetch_space_token = PREFETCH_SPACE

        if IS_INDEXER_OFFLOAD:
            self.indexer_last_query = None
            self.indexer_last_weight = None

        self.init_gsa_metadata(vllm_config)
        self.swap_index = []
        self.prefetch_topk = []
        self.warmup_topk = []
        self.is_all_gsa = False
        self.is_test = False
        self.last_test_step = 0
        self.req_ids_bs = []
        ##### indexer offload
        self.indexer_k_cache_sparse = [None] * self.layer_num
        if self.rank == 0:
            self.indexer_cpu_shared_pool = GSASharedCPUPool(self.indexer_sparse_num_all)

    def _init_prefetch_buffers(self, vllm_config: VllmConfig):
        dump_max_num = math.ceil(self.max_num_scheduled_tokens / self.block_size) * 2
        if self.enable_sparse_li_c8:
            self._init_c8_dump_tmps()
        if self.enable_sparse_sfa_c8:
            self.k_dim = get_sfa_qsfa_packed_head_dim(
                vllm_config.model_config.hf_text_config.kv_lora_rank,
                vllm_config.model_config.hf_text_config.qk_rope_head_dim,
            )
        else:
            self.k_dim = vllm_config.model_config.hf_text_config.kv_lora_rank
        self._init_indexer_pc_buffers(vllm_config, dump_max_num)
        self.init_host_slabs_from_kv(self.num_slots)
        self.prefetch_engine.prefetch_engine_c.set_kv_buffer(
            self._buff_host_k,
            self._buff_host_v,
            self._buff_device_k,
            self._buff_device_v,
            self._load_index_host,
            self._load_index_device,
        )
        self.gsa_swap_topk_cpu_ptr = None
        self.gsa_swap_topk_npu_ptr = None
        if vllm_config.speculative_config:
            self.select_gsa_prefetch_topk = torch.zeros(
                (self.topk_layer_num, self.max_bs, 1, 2048),
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            ).contiguous()

    def _init_c8_dump_tmps(self):
        block_num = math.ceil(self.max_model_len / self.block_size)
        # dtype 跟随 indexer(li) c8 cache：A5=fp8+fp32 scale，A2/A3=int8+fp16
        self.indexer_pc_dump_tmp_c8 = torch.empty(
            (block_num, self.block_size, 1, 128),
            dtype=self.li_c8_k_dtype,
            device=self.device,
            pin_memory=False,
        )
        self.indexer_pc_dump_scale_tmp = torch.empty(
            (block_num, self.block_size, 1, 1),
            dtype=self.li_c8_scale_dtype,
            device=self.device,
            pin_memory=False,
        )

    def _init_indexer_pc_buffers(self, vllm_config: VllmConfig, dump_max_num: int):
        self.indexer_pc_dump_tmp = torch.empty(
            (math.ceil(self.max_model_len / self.block_size), self.block_size, 1, 128),
            dtype=self.indexer_dtype,
            device=self.device,
            pin_memory=False,
        )
        # 0: all_hit_blockid, 1: all_mv_blockid
        self.indexer_pc_hit_index = TopkIndices(
            (
                2,
                vllm_config.scheduler_config.max_num_seqs,
                math.ceil(self.max_model_len / self.block_size),
            ),
            self.device,
            torch.int32,
        )
        # 0: dump_vllm_id, 1: dump_gsa_id
        self.indexer_pc_dump_index = DSAInputStruct(
            (2, dump_max_num), self.device, torch.int32
        )
        self.indexer_pc_dump_num = 0
        self.indexer_pc_hit_num = []
        self.init_host_slabs_from_kv(self.num_slots)
        self.prefetch_engine.prefetch_engine_c.set_kv_buffer(
            self._buff_host_k,
            self._buff_host_v,
            self._buff_device_k,
            self._buff_device_v,
            self._load_index_host,
            self._load_index_device,
        )
        self.gsa_swap_topk_cpu_ptr = None
        self.gsa_swap_topk_npu_ptr = None
        if vllm_config.speculative_config:
            self.select_gsa_prefetch_topk = torch.zeros(
                (self.topk_layer_num, self.max_bs, 1, 2048),
                dtype=torch.int32,
                device="cpu",
                pin_memory=True,
            ).contiguous()

    def init_gsa_metadata(self, vllm_config):
        if not IS_OPEN_GSA or not self.is_decode_node:
            return
        self.cudagraph_capture_sizes = (
            vllm_config.compilation_config.cudagraph_capture_sizes
        )
        max_graph_bs = self.max_bs * self.num_spec_tokens
        if self.cudagraph_capture_sizes:
            max_graph_bs = max(max_graph_bs, max(self.cudagraph_capture_sizes))
        self._init_gsa_dsa_buffers(vllm_config, max_graph_bs)
        self._init_gsa_swap_buffers(max_graph_bs)
        if IS_INDEXER_OFFLOAD:
            self._init_gsa_indexer_buffers(max_graph_bs)

    def _init_gsa_dsa_buffers(self, vllm_config: VllmConfig, max_graph_bs: int):
        self.dsa_block_table = TopkIndices(  # 78 * bs * 512 * 4
            (
                self.topk_layer_num,
                self.max_bs,
                vllm_config.model_config.max_model_len // self.block_size,
            ),
            self.device,
            torch.int32,
        )
        self.dsa_seq_len = DSAInputStruct((self.max_bs), self.device, torch.int32)
        self.dsa_slot_mapping = DSAInputStruct(  # 8192 * 4
            vllm_config.scheduler_config.max_num_batched_tokens,
            self.device,
            torch.int32,
        )
        self.gsa_prefetch_index = DSAInputStruct(
            (max_graph_bs), self.device, torch.int64
        )
        self.gsa_prefetch_topk = TopkIndices(  # 78 * bs * 2048 * 4
            (self.topk_layer_num, max_graph_bs, 1, 2048), self.device, torch.int32
        )
        self.gsa_swap_index = DSAInputStruct(
            (max_graph_bs + 2), self.device, torch.int64
        )

    def _init_gsa_swap_buffers(self, max_graph_bs: int):
        # actual_sparse_lengths：req 域索引（下标 i = batch 内第 i 个请求；swap req
        # 填 SPA_TOKENS_LEN、真实 req 填 DEFAULT_TOPK_LEN、padding req 填 0），
        # kernel 按 bIdx 逐 req 读取。容量 max_graph_bs + 2 仅为上界。
        self.actual_sparse_lengths = DSAInputStruct(
            (self.layer_num, max_graph_bs + 2), self.device, torch.int32
        )
        self.gsa_swap_topk = TopkIndices(  # 78 * bs * 4096 * 4
            (self.topk_layer_num, (max_graph_bs + 2), 1, SPA_TOKENS_LEN),
            self.device,
            torch.int32,
        )
        self.gsa_warmup_index = DSAInputStruct(
            (self.max_bs * WARMUP_TOPK_LEN), self.device, torch.int64
        )
        self.gsa_warmup_topk = TopkIndices(
            (self.topk_layer_num, self.max_bs * WARMUP_TOPK_LEN, 1, 2048),
            self.device,
            torch.int32,
        )
        self.gsa_prefill_query = torch.tensor(
            list(
                range(
                    self.num_spec_tokens,
                    (self.max_bs + 1) * self.num_spec_tokens,
                    self.num_spec_tokens,
                )
            ),
            device=self.device,
            dtype=torch.int32,
        )
        self.gsa_topk_win_tmp = torch.zeros(
            (max_graph_bs + 2, SPA_TOKENS_LEN),
            dtype=torch.int32,
            device=self.device,
        )
        self.gsa_swap_topk_bs = self.gsa_swap_topk.cpu.shape[1]

    def _init_gsa_indexer_buffers(self, max_graph_bs: int):
        # indexer_last_query 存 li_c8 量化后的 q_li（aclnnGather 要求 src/dst
        # 同 dtype）；indexer_last_weight 存模型 dtype 的 weights（sfa_v1_patch
        # 中 weights = kw[:, head_dim:] 恒为模型 dtype，不随 li_c8 量化）。
        self.indexer_last_query = TopkIndices(  # 78 * bs * 32 * 128 * 2
            (self.layer_num, max_graph_bs, 32, 128), self.device, self.li_c8_k_dtype
        )
        self.indexer_last_weight = TopkIndices(  # 78 * bs * 32 * 2
            (self.layer_num, max_graph_bs, 32), self.device, self.indexer_dtype
        )
        self.indexer_last_q_index = DSAInputStruct(
            (max_graph_bs), self.device, torch.int64
        )

    def bind_cpus(self):
        try:
            binder = CpuAlloc(self.local_rank)
        except TypeError:
            device_info = DeviceInfo()
            npu_id = device_info.running_npu_list[self.local_rank]
            binder = CpuAlloc(self.local_rank, npu_id)
        binder.build_cpu_pools()
        binder.allocate()
        current_npu = binder.device_info.running_npu_list[self.local_rank]
        cpu_pool = binder.npu_cpu_pool.get(current_npu, [])
        if not cpu_pool:
            return None, None
        anchor_cpu = cpu_pool[0]
        numa_node = binder.cpu_node.get(anchor_cpu)

        gsa_thread_num = 20
        if IS_INDEXER_OFFLOAD:
            gsa_thread_num = 24

        if len(binder.assign_main[current_npu]) > gsa_thread_num:
            return numa_node, binder.assign_main[current_npu][-1 * gsa_thread_num :]
        else:
            return numa_node, binder.assign_main[current_npu][1:]

    def _find_store_connector(self, kv_group):
        """定位持有有效 store 的 connector 对象，未找到则返回 None。
        兼容 PD 混合（普通 connector）与 PD 分离（AscendMultiConnector）两种模式。"""
        if type(kv_group).__name__ != "AscendMultiConnector":
            connector = kv_group
            if not hasattr(connector, "store") and hasattr(connector, "connector"):
                connector = connector.connector
                logger.info(
                    "[GSA Store Inject] using kv_transfer_group.connector, connector_type=%s",
                    type(connector).__name__,
                )
            return connector
        if not hasattr(kv_group, "_connectors"):
            logger.info(
                "[GSA Store Inject] _connectors missing in AscendMultiConnector, ERROR"
            )
            return None
        for one_connect in kv_group._connectors:
            if hasattr(one_connect, "store"):
                logger.info(
                    "[GSA Store Inject] AscendMultiConnector get store. connector_type=%s",
                    type(one_connect).__name__,
                )
                return one_connect
            if hasattr(one_connect, "connector") and one_connect.connector is not None:
                connector = one_connect.connector
                if hasattr(connector, "store"):
                    return connector
                logger.info(
                    "[GSA Store Inject] connector has no store, keep searching. connector_type=%s",
                    type(connector).__name__,
                )
        return None

    def _inject_store_v1(self, connector) -> bool:
        """将 C++ store 指针注入 prefetch engine 并校验，失败返回 False"""
        store_ptr = connector.store.cc_store()
        if store_ptr == 0:
            logger.info(
                "[GSA Store Inject] cc_store() returned 0 (null pointer), "
                "C++ backend not ready, will retry later"
            )
            return False
        self.prefetch_engine.prefetch_engine_c.set_store_v1(store_ptr)
        layout = getattr(connector, "kv_cache_layout", None)
        tensor_count = 3 if self.enable_sparse_sfa_c8 else 4
        if layout is not None:
            tensor_count = len(layout.tensor_size_list)
            if tensor_count > 0:
                self.prefetch_engine.prefetch_engine_c.set_store_tensor_count(
                    tensor_count
                )
                logger.info("[GSA Store Inject] store tensor count=%d", tensor_count)
        actual_store_ptr = self.prefetch_engine.prefetch_engine_c.get_store_v1_ptr()
        cpp_self_ptr = self.prefetch_engine.prefetch_engine_c.get_self_ptr()
        self.ucm_prefetch_engine.store_init(store_ptr, self.layer_num, tensor_count)
        logger.info(
            "[GSA Store Inject] C++ verify cpp_self=%s, expected_store=%s, actual_store=%s",
            hex(cpp_self_ptr),
            hex(store_ptr),
            hex(actual_store_ptr),
        )
        if actual_store_ptr != store_ptr:
            raise RuntimeError(
                "StoreV1 pointer verification failed: "
                f"expected={hex(store_ptr)}, actual={hex(actual_store_ptr)}"
            )
        self._store_injected = True
        logger.info(
            "[GSA Store Inject] SUCCESS store_ptr=%s, cpp_self=%s",
            hex(store_ptr),
            hex(cpp_self_ptr),
        )
        return True

    def _log_store_inject_retry(self, reason: str) -> None:
        """Log a store-injection retry and escalate to an error after
        ``_store_inject_max_retries`` consecutive attempts."""
        if self._store_inject_retries >= self._store_inject_max_retries:
            logger.error(
                "[GSA Store Inject] FAILED after %d attempts (%s); "
                "GSA merge path is not usable without the store pointer.",
                self._store_inject_retries,
                reason,
            )
            raise RuntimeError(
                f"[GSA Store Inject] store injection failed after "
                f"{self._store_inject_retries} attempts: {reason}"
            )
        logger.info(
            "[GSA Store Inject] %s (attempt %d/%d), will retry later",
            reason,
            self._store_inject_retries,
            self._store_inject_max_retries,
        )

    def _ensure_store_injected(self):
        if self._store_injected:
            return
        self._store_inject_retries += 1
        try:
            kv_group = get_kv_transfer_group()
            logger.info(
                "[GSA Store Inject] kv_group_type=%s, has_store=%s, has_connector=%s",
                type(kv_group).__name__,
                hasattr(kv_group, "store"),
                hasattr(kv_group, "connector"),
            )
            connector = self._find_store_connector(kv_group)
            if connector is None:
                self._log_store_inject_retry(
                    "no connector with a store (PD-separated multi-connector?)"
                )
                return
            if not hasattr(connector, "store"):
                self._log_store_inject_retry(
                    f"connector type={type(connector).__name__} has no 'store' attribute"
                )
                return
            if connector.store is None:
                self._log_store_inject_retry(
                    "connector.store is None (Worker role before register_kv_caches?)"
                )
                return
            if not self._inject_store_v1(connector):
                self._log_store_inject_retry(
                    "cc_store() returned 0 (null pointer), C++ backend not ready"
                )
                return
        except Exception as e:
            if self._store_inject_retries >= self._store_inject_max_retries:
                logger.error(
                    "[GSA Store Inject] FAILED with exception after %d attempts: %s",
                    self._store_inject_retries,
                    e,
                )
                raise
            logger.info(
                "[GSA Store Inject] FAILED with exception (attempt %d/%d): %s, "
                "will retry later",
                self._store_inject_retries,
                self._store_inject_max_retries,
                e,
            )

    def _inject_block_hashes(
        self, req_id, block_idxs, pool_slots, inject_indexer=False
    ):
        req_meta = self.gsa_metadata.gsa_stats[req_id]
        if req_id in self._block_hash_injected_reqs:
            return
        if req_meta.block_hashes is None:
            return
        assert len(block_idxs) == len(pool_slots)
        ids = np.ascontiguousarray(
            np.frombuffer(b"".join(req_meta.block_hashes), dtype=np.uint8)
        )
        k_refs = [
            self._slab_preempt_k_ptr + self._slab_preempt_k_offset * s
            for s in pool_slots
        ]
        if not self.enable_sparse_sfa_c8:
            v_refs = [
                self._slab_preempt_v_ptr + self._slab_preempt_v_offset * s
                for s in pool_slots
            ]
        else:
            v_refs = []

        self.prefetch_engine.prefetch_engine_c.set_blocks_map(
            req_id, ids, len(req_meta.block_hashes), block_idxs, k_refs, v_refs
        )
        if IS_INDEXER_OFFLOAD and inject_indexer:
            i_refs = [
                self.indexer_cache_preempt_i_ptr
                + self.indexer_cache_preempt_i_offset * s
                for s in pool_slots
            ]
            self.prefetch_engine.prefetch_engine_c.set_last_indexer_block(
                req_id, block_idxs, i_refs
            )

        self.log.info(
            f"[GSA Block Hash Inject] FINISH set_blocks_map for req_id={req_id}"
        )
        self._block_hash_injected_reqs.add(req_id)

    def _prefetch_cache_blocks(
        self,
        index_in_batch: int,
        indexer_cache: torch.Tensor,
        vllm_indexer_cache: torch.Tensor,
        indexer_tmp: torch.Tensor,
    ) -> None:
        """将 vllm 缓存中命中块 gather 到 tmp，再 scatter 进 indexer 缓存"""
        hit_num = self.indexer_pc_hit_num[index_in_batch]
        block_view = self.block_size * vllm_indexer_cache.shape[-1]
        gathered = indexer_tmp[:hit_num].view(-1, block_view)
        torch.ops._C_gsa.gsa_gather_copy(
            gathered,
            vllm_indexer_cache.view(-1, block_view),
            self.indexer_pc_hit_index.npu[0][index_in_batch][:hit_num]
            .view(-1, 1)
            .expand((hit_num, block_view)),
        )
        torch.ops._C_gsa.gsa_scatter_copy(
            indexer_cache.view(-1, block_view),
            gathered,
            self.indexer_pc_hit_index.npu[1][index_in_batch][:hit_num]
            .view(-1, 1)
            .expand((hit_num, block_view)),
        )

    def _prefetch_scale_blocks(
        self,
        index_in_batch: int,
        indexer_scale: torch.Tensor,
        vllm_indexer_scale: torch.Tensor,
    ) -> None:
        """c8 场景：将命中块的 scale gather/scatter 到 indexer 缓存"""
        hit_num = self.indexer_pc_hit_num[index_in_batch]
        gathered = self.indexer_pc_dump_scale_tmp[:hit_num].view(-1, self.block_size)
        torch.ops._C_gsa.gsa_gather_copy(
            gathered,
            vllm_indexer_scale.view(-1, self.block_size),
            self.indexer_pc_hit_index.npu[0][index_in_batch][:hit_num]
            .view(-1, 1)
            .expand((hit_num, self.block_size)),
        )
        torch.ops._C_gsa.gsa_scatter_copy(
            indexer_scale.view(-1, self.block_size),
            gathered,
            self.indexer_pc_hit_index.npu[1][index_in_batch][:hit_num]
            .view(-1, 1)
            .expand((hit_num, self.block_size)),
        )

    def attention_begin(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_name: str,
        forward_context: ForwardContext,
        output: Optional[torch.Tensor] = None,
        phase: Optional[str] = None,
        k_hash: Optional[torch.Tensor] = None,
        decode_ql_nope: Optional[torch.Tensor] = None,
        decode_q_pe: Optional[torch.Tensor] = None,
        *,
        indexer_cache: Optional[torch.Tensor] = None,
        indexer_scale: Optional[torch.Tensor] = None,
        vllm_indexer_cache: Optional[torch.Tensor] = None,
        vllm_indexer_scale: Optional[torch.Tensor] = None,
        has_indexer: Optional[bool] = True,
        use_li_c8: Optional[bool] = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if not IS_OPEN_GSA or not self.is_decode_node:
            return query, key, value, output
        if IS_PERFORMANCE_LOG:
            start = time.perf_counter()
        layer_id = int(layer_name.split(".")[2])
        if layer_id >= self.layer_num:
            return query, key, value, output
        self.init_kvcache_ptrs(
            [key, value, vllm_indexer_cache, vllm_indexer_scale],
            indexer_cache,
            indexer_scale,
            layer_id,
        )
        if not has_indexer:
            return query, key, value, output
        use_li_c8 = bool(use_li_c8) and self.enable_sparse_li_c8
        indexer_tmp = (
            self.indexer_pc_dump_tmp_c8 if use_li_c8 else self.indexer_pc_dump_tmp
        )
        for req_id in self.req_ids_bs:
            index_in_batch = self.gsa_metadata.gsa_stats[req_id].index_in_batch
            if self.indexer_pc_hit_num[index_in_batch] <= 0:
                continue
            self._prefetch_cache_blocks(
                index_in_batch, indexer_cache, vllm_indexer_cache, indexer_tmp
            )
            if use_li_c8:
                self._prefetch_scale_blocks(
                    index_in_batch, indexer_scale, vllm_indexer_scale
                )
        return query, key, value, output

    def get_num_output_tokens(self, req_id):
        num_output_tokens = self.gsa_metadata.gsa_stats[req_id].num_output_tokens
        return num_output_tokens

    # @time_us
    def _init_dsa_input_buffers(self, req_ids_bs):
        dsa_seq_len = [None] * len(req_ids_bs)
        slot_mapping = [None] * len(req_ids_bs)
        self.indexer_pc_hit_num = [None] * len(req_ids_bs)
        dump_vllm_id = [None] * len(req_ids_bs)
        dump_gsa_id = [None] * len(req_ids_bs)
        self.dsa_block_table.np[:] = 0  # 保证长度一致
        self.dsa_slot_mapping.np[:] = -1
        self.dsa_seq_len.np[:] = 1
        self.indexer_pc_hit_index.np[:] = 0
        return dsa_seq_len, slot_mapping, dump_vllm_id, dump_gsa_id

    def _update_dsa_block_table(self, req_id, dsa_seq_len):
        req_meta = self.gsa_metadata.gsa_stats[req_id]
        slots = req_meta.indexer_slab_host_slot
        index_in_batch = req_meta.index_in_batch
        self.dsa_block_table.np[:, index_in_batch, : len(slots)] = slots
        if req_meta.is_gsa() and not self.is_prefetch_token:
            dsa_seq_len[index_in_batch] = 128
        else:
            dsa_seq_len[index_in_batch] = req_meta.get_seq_len()
        if IS_INDEXER_OFFLOAD and req_meta.is_indexer_init:
            dsa_seq_len[index_in_batch] = req_meta.get_indexer_sparse_len()
            if req_meta.add_blocks_len:
                req_meta.indexer_block_tables[:, req_meta.indexer_sparse_len() - 1] = (
                    slots[-1]
                )
                self.prefetch_engine.prefetch_engine_c.update_indexer_map(
                    req_id, len(req_meta.slab_host_slot) - 1
                )
            indexer_layer_ids = list(dict.fromkeys(self.topk_layer_info))
            self.dsa_block_table.np[
                :, index_in_batch, : req_meta.indexer_sparse_len()
            ] = req_meta.indexer_block_tables[
                indexer_layer_ids, : req_meta.indexer_sparse_len()
            ]
        return req_meta, slots, index_in_batch

    def _calc_decode_slot_mapping(self, req_meta, slots, index_in_batch, slot_mapping):
        if self.num_spec_tokens == 1:
            slot_mapping[index_in_batch] = [
                slots[-1] * self.block_size
                + (req_meta.get_seq_len() - 1) % self.block_size
            ]
        else:
            slot_mapping[index_in_batch] = [None] * self.num_spec_tokens
            if (
                req_meta.get_seq_len() % self.block_size < self.num_spec_tokens
                and req_meta.get_seq_len() % self.block_size != 0
            ):
                x = req_meta.get_seq_len() % self.block_size
                slot_mapping[index_in_batch] = list(
                    range(
                        slots[-2] * self.block_size
                        + self.block_size
                        - (self.num_spec_tokens - x),
                        slots[-2] * self.block_size + self.block_size,
                    )
                ) + [i + slots[-1] * self.block_size for i in range(x)]
            else:
                if req_meta.get_seq_len() % self.block_size == 0:
                    slot_mapping[index_in_batch] = list(
                        range(
                            slots[-1] * self.block_size
                            + self.block_size
                            - self.num_spec_tokens,
                            slots[-1] * self.block_size + self.block_size,
                        )
                    )
                else:
                    slot_mapping[index_in_batch] = list(
                        range(
                            slots[-1] * self.block_size
                            + (req_meta.get_seq_len() % self.block_size)
                            - self.num_spec_tokens,
                            slots[-1] * self.block_size
                            + (req_meta.get_seq_len() % self.block_size),
                        )
                    )

    def _calc_prefill_slot_mapping(
        self,
        req_id,
        req_meta,
        slots,
        index_in_batch,
        slot_mapping,
        dump_vllm_id,
        dump_gsa_id,
    ):
        slot_mapping[index_in_batch] = []
        if math.ceil(req_meta.get_seq_len() / self.block_size) == len(slots):
            if req_meta.num_computed_tokens != req_meta.slot_mapping_cal_len:
                hit_num = math.ceil(req_meta.num_computed_tokens / self.block_size)
                max_hit = min(len(req_meta.blocks), len(slots))
                if hit_num > max_hit:
                    self.log.warning(
                        f"[PREFILL] clamp hit_num req={req_id} "
                        f"hit_num={hit_num} nblocks={len(req_meta.blocks)} "
                        f"nslots={len(slots)} nct={req_meta.num_computed_tokens}"
                    )
                    hit_num = max_hit
                self.indexer_pc_hit_num[index_in_batch] = hit_num
                self.indexer_pc_hit_index.np[0][index_in_batch][:hit_num] = (
                    req_meta.blocks[:hit_num]
                )
                self.indexer_pc_hit_index.np[1][index_in_batch][:hit_num] = slots[
                    :hit_num
                ]
            dump_list = list(
                range(
                    req_meta.num_computed_tokens // self.block_size,
                    req_meta.get_seq_len() // self.block_size,
                )
            )  # 适配mtp  127时申请2个BLock
            dump_vllm_id[index_in_batch] = [req_meta.blocks[x] for x in dump_list]
            dump_gsa_id[index_in_batch] = [slots[x] for x in dump_list]
            for one_token in range(
                req_meta.num_computed_tokens, req_meta.get_seq_len()
            ):
                block_idx = int(one_token / self.block_size)
                slot_idx = one_token % self.block_size
                slot_mapping[index_in_batch].append(
                    slots[block_idx] * self.block_size + slot_idx
                )
            req_meta.slot_mapping_cal_len = req_meta.get_seq_len()
        else:
            self._log_prefill_slot_mismatch(req_id, req_meta, slots)

    def _log_prefill_slot_mismatch(self, req_id, req_meta, slots):
        """prefill slot 映射不匹配（slab 容量 < 序列块数）时的诊断日志。"""
        self.log.error(
            f"[GSA] ERROR indexer_slab_host_slot is small than seq len for req_id {req_id}\n"
        )
        self.log.error(
            f"[GSA] ERROR indexer_slab_host_slot len {len(slots)} seq_len {req_meta.get_seq_len()}\n"
        )
        self.log.error(
            f"[GSA] ERROR prompt len {req_meta.num_prompt_tokens}"
            f"is swap {req_id in self.preempt_req_output_tokens}\n"
        )
        self.log.error(
            f"[GSA] ERROR num_computed_tokens {req_meta.num_computed_tokens}"
            f"num_output_tokens {req_meta.num_output_tokens}\n"
        )

    def _update_req_slot_mapping(
        self,
        req_id,
        req_meta,
        slots,
        index_in_batch,
        slot_mapping,
        dump_vllm_id,
        dump_gsa_id,
    ):
        self.indexer_pc_hit_num[index_in_batch] = 0
        dump_vllm_id[index_in_batch] = []
        dump_gsa_id[index_in_batch] = []
        # 区分 PD 分离与 PD 混合模式：
        # - PD 混合：stage() == DECODE 表示已进入 decode 阶段。
        # - PD 分离：num_output_tokens >= 1 表示已生成首个 output token。
        if req_meta.is_decode_only():
            self._calc_decode_slot_mapping(
                req_meta, slots, index_in_batch, slot_mapping
            )
        else:
            self._calc_prefill_slot_mapping(
                req_id,
                req_meta,
                slots,
                index_in_batch,
                slot_mapping,
                dump_vllm_id,
                dump_gsa_id,
            )

    def _copy_dsa_input_to_npu(
        self, dsa_seq_len, slot_mapping, dump_vllm_id, dump_gsa_id
    ):
        all_slot_mapping = [item for sublist in slot_mapping for item in sublist]
        dump_gsa_id_all = [item for sublist in dump_gsa_id for item in sublist]
        dump_vllm_id_all = [item for sublist in dump_vllm_id for item in sublist]
        self.indexer_pc_dump_num = len(dump_gsa_id_all)
        self.indexer_pc_dump_index.np[0][: self.indexer_pc_dump_num] = dump_vllm_id_all
        self.indexer_pc_dump_index.np[1][: self.indexer_pc_dump_num] = dump_gsa_id_all
        self.indexer_pc_dump_index.copy_to_npu(-1)
        self.indexer_pc_hit_index.copy_to_npu(-1)
        self.dsa_slot_mapping.np[: len(all_slot_mapping)] = all_slot_mapping
        self.dsa_seq_len.np[: len(dsa_seq_len)] = dsa_seq_len
        self.dsa_slot_mapping.copy_to_npu(-1)
        self.dsa_block_table.copy_to_npu(-1)
        self.dsa_seq_len.copy_to_npu(-1)
        return len(all_slot_mapping)

    def get_dsa_input(self, attn_metadata):
        if IS_PERFORMANCE_LOG:
            time_seq_len = 0
            time_slot_mapping = 0
            time_copy_to_npu = 0
        req_ids_bs = self.req_ids_bs
        dsa_seq_len, slot_mapping, dump_vllm_id, dump_gsa_id = (
            self._init_dsa_input_buffers(req_ids_bs)
        )
        for req_id in req_ids_bs:
            if IS_PERFORMANCE_LOG:
                start = time.perf_counter()
            req_meta, slots, index_in_batch = self._update_dsa_block_table(
                req_id, dsa_seq_len
            )
            if IS_PERFORMANCE_LOG:
                time_seq_len += (time.perf_counter() - start) * 1_000_000
                start = time.perf_counter()
            self._update_req_slot_mapping(
                req_id,
                req_meta,
                slots,
                index_in_batch,
                slot_mapping,
                dump_vllm_id,
                dump_gsa_id,
            )
            if IS_PERFORMANCE_LOG:
                time_slot_mapping += (time.perf_counter() - start) * 1_000_000
        if IS_PERFORMANCE_LOG:
            self.log.info(
                f"[GSA Time] get_dsa_input for rank {self.rank} time_seq_len {time_seq_len}"
                f"time_slot_mapping {time_slot_mapping}"
            )
            start = time.perf_counter()
        result = self._copy_dsa_input_to_npu(
            dsa_seq_len, slot_mapping, dump_vllm_id, dump_gsa_id
        )
        if IS_PERFORMANCE_LOG:
            time_copy_to_npu = (time.perf_counter() - start) * 1_000_000
            self.log.info(
                f"[GSA Time] get_dsa_input for rank {self.rank} time_copy_to_npu {time_copy_to_npu}"
            )
        for attn in attn_metadata.values():
            attn.gsa_slot_len = result

    def _update_prefetch_status_all(self, sched_is_prefetch=None):
        if len(self.need_prefetch_index) > 0:
            # 条件变量等待（µs 级唤醒）替代 sleep 轮询；外层 while 为超时兜底。
            while self.prefetch_engine.prefetch_engine_c.get_prefetch_status():
                self.prefetch_engine.prefetch_engine_c.wait_prefetch_idle(1000)
            self.is_prefetch_token = True
        elif len(self.gsa_index) > 0:
            if self._async_prefetch_status and sched_is_prefetch is not None:
                self.is_prefetch_token = bool(sched_is_prefetch)
            else:
                is_done = not self.prefetch_engine.prefetch_engine_c.get_prefetch_status()
                self.prefetch_status_sm.update_prefetch_status(
                    is_done, self.prefetch_engine.step_time
                )
                self.prefetch_status_sm.update_version(self.prefetch_engine.step_time)
                self.is_prefetch_token = self.prefetch_status_sm.is_version_same(
                    self.prefetch_engine.step_time
                )

    def _reset_gsa_buffers_all(self):
        self.prefetch_topk = []
        self.warmup_topk = []
        self.swap_index = []
        self.select_block_index.np[:] = 0
        self.gsa_swap_index.np[:] = 0
        self.gsa_prefetch_index.np[:] = 0
        # actual_sparse_lengths 默认填充 DEFAULT_TOPK_LEN（per-req 语义）：
        # 非 swap 真实 req 的有效 topk 长度。swap req 的位置在 _collect_gsa_tokens
        # 中按 index_in_batch 覆写为 SPA_TOKENS_LEN；图模式 padding req 区域在
        # _copy_gsa_buffers_to_npu 中清 0。
        self.actual_sparse_lengths.np[:] = DEFAULT_TOPK_LEN

    def _init_indexer_offload_all(self):
        if not IS_INDEXER_OFFLOAD:
            return
        self.indexer_last_q_index_tmp = []
        self.indexer_last_q_index_fb = [0]
        self.need_indexer_sparse_bs = []
        self.need_indexer_sparse_reqs = []
        self.need_cal_k_mean = []
        self.indexer_last_q_index.np[:] = 0
        self.is_prefetch_indexer = False
        if self.prefetch_engine.step_time % 10 == 0:
            self.is_prefetch_indexer = True
        else:
            for req_id in self.req_ids_bs:
                req_meta = self.gsa_metadata.gsa_stats[req_id]
                if (
                    req_meta.num_prompt_tokens > INDEXER_PREFETCH_TOKENS
                    and req_meta.is_last_chunk()
                ):
                    self.is_prefetch_indexer = True
                    break

    def _sched_collect_meta_matches(self, meta) -> bool:
        if list(meta.get("order", [])) != list(self.req_ids_bs):
            return False
        expect = []
        expect_lens = []
        for req_id in self.req_ids_bs:
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            if req_meta.is_gsa() and req_meta.is_gsa_init:
                expect.append(req_id)
                expect_lens.append(req_meta.get_spase_len())
        if expect != list(meta.get("use_req_ids", [])):
            return False
        if list(meta.get("query_locals", [])) != list(
            self.model_input["query_locals"]
        ):
            return False
        if expect_lens != list(meta.get("seq_lens", [])):
            return False
        if bool(self.is_prefetch_token) != bool(meta.get("prefetch_topk")):
            return False
        return True

    def _apply_sched_collect_meta(self, meta) -> tuple[int, float, float]:
        self.warmup_topk = [list(w) for w in meta["warmup_topk"]]
        self.prefetch_topk = (
            [list(p) for p in meta["prefetch_topk"]]
            if self.is_prefetch_token
            else []
        )
        self.swap_index = list(meta["swap_tokens"])
        swap_pairs = [list(p) for p in meta["swap_pairs"]]
        seq_lens = list(meta["seq_lens"])
        use_req_ids = list(meta["use_req_ids"])
        req_cnt = meta["req_cnt"]
        use_tokens_ptrs = []
        for cnt_idx, req_id in enumerate(use_req_ids):
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            index_in_batch = req_meta.index_in_batch
            if self.is_prefetch_token:
                tmp = req_meta.use_tokens
                req_meta.use_tokens = req_meta.prefetch_use_token
                req_meta.prefetch_use_token = tmp
                self.prefetch_engine.prefetch_engine_c.set_topk_indices(
                    req_id, req_meta.prefetch_use_token.cpu
                )
            use_tokens_ptrs.append(req_meta.use_tokens.ptr)
            self.select_block_index.np[cnt_idx] = index_in_batch
            self.actual_sparse_lengths.np[:, index_in_batch] = self.sfa_layer_win
        self._pre_swap_tokens_all(use_tokens_ptrs, seq_lens, swap_pairs, use_req_ids)
        return req_cnt, 0.0, 0.0

    def _debug_compare_collect(self, meta):
        ql = self.model_input["query_locals"]
        warmup, prefetch, pairs, tokens, reqs, lens = [], [], [], [], [], []
        for idx, req_id in enumerate(self.req_ids_bs):
            rm = self.gsa_metadata.gsa_stats[req_id]
            if rm.num_prompt_tokens <= SEG_PREFILL_THRESHOLD or (
                not rm.is_last_chunk() and rm.stage() == SequenceStage.PREFILL
            ):
                continue
            if rm.is_last_chunk():
                need = min(rm.num_scheduled_tokens, WARMUP_TOPK_LEN)
                warmup.append([list(range(ql[idx + 1] - need, ql[idx + 1])), need, req_id])
            if rm.is_gsa() and rm.is_gsa_init:
                prefetch.append([list(range(ql[idx], ql[idx + 1])), req_id])
                pairs.append([len(tokens), len(tokens) + self.num_spec_tokens])
                reqs.append(req_id)
                lens.append(rm.get_spase_len())
                for i in range(ql[idx], ql[idx + 1]):
                    tokens.append(i)
        for name, a, b in (
            ("warmup", warmup, meta.get("warmup_topk")),
            ("prefetch", prefetch, meta.get("prefetch_topk")),
            ("pairs", pairs, meta.get("swap_pairs")),
            ("tokens", tokens, meta.get("swap_tokens")),
            ("reqs", reqs, meta.get("use_req_ids")),
            ("lens", lens, meta.get("seq_lens")),
        ):
            if a != b:
                self.log.info(f"[GSA COLLECT DEBUG] {name}: worker={a} sched={b}")

    def _collect_and_swap_tokens_all(self) -> tuple[int, float, float]:
        meta = self._sched_collect_meta
        if os.getenv("UCM_GSA_COLLECT_DEBUG", "0") == "1" and meta is not None:
            self._debug_compare_collect(meta)
        if (
            IS_SCHED_COLLECT
            and meta is not None
            and not IS_INDEXER_OFFLOAD
            and self._sched_collect_meta_matches(meta)
        ):
            return self._apply_sched_collect_meta(meta)
        req_cnt = 0
        prefetch_req_pre = 0
        use_tokens_ptrs = []
        seq_lens = []
        swap_index = []
        use_req_ids = []
        for req_id in self.req_ids_bs:
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            if req_meta.num_prompt_tokens <= SEG_PREFILL_THRESHOLD or (
                not req_meta.is_last_chunk()
                and req_meta.stage() == SequenceStage.PREFILL
            ):
                continue
            index_in_batch = req_meta.index_in_batch
            query_local = self.model_input["query_locals"]
            if (
                IS_INDEXER_OFFLOAD
                and req_meta.num_prompt_tokens > INDEXER_PREFETCH_TOKENS
            ):
                self._collect_indexer_meta(
                    req_id, req_meta, index_in_batch, query_local
                )
            if IS_PERFORMANCE_LOG:
                start = time.perf_counter()
            self._collect_warmup_topk(req_id, req_meta, index_in_batch, query_local)
            if req_meta.is_gsa() and req_meta.is_gsa_init:
                req_cnt = self._collect_gsa_tokens(
                    req_id,
                    req_meta,
                    index_in_batch,
                    query_local,
                    req_cnt,
                    use_tokens_ptrs,
                    seq_lens,
                    swap_index,
                    use_req_ids,
                )
            if IS_PERFORMANCE_LOG:
                prefetch_req_pre += (time.perf_counter() - start) * 1_000_000
        if IS_PERFORMANCE_LOG:
            start = time.perf_counter()
        self._pre_swap_tokens_all(use_tokens_ptrs, seq_lens, swap_index, use_req_ids)
        time_update_tokens = 0
        if IS_PERFORMANCE_LOG:
            time_update_tokens = (time.perf_counter() - start) * 1_000_000
        return req_cnt, prefetch_req_pre, time_update_tokens

    def _collect_indexer_meta(self, req_id, req_meta, index_in_batch, query_local):
        if not (
            IS_INDEXER_OFFLOAD and req_meta.num_prompt_tokens > INDEXER_PREFETCH_TOKENS
        ):
            return
        self.need_cal_k_mean.append(req_id)
        if self.is_prefetch_indexer:
            self.need_indexer_sparse_bs.append(index_in_batch)
            self.need_indexer_sparse_reqs.append(req_id)
            if req_meta.is_last_chunk():
                self.indexer_last_q_index_tmp.append(
                    [query_local[index_in_batch + 1] - 1]
                )
                self.indexer_last_q_index_fb.append(1)
            else:
                self.indexer_last_q_index_tmp.append(
                    list(
                        range(
                            query_local[index_in_batch], query_local[index_in_batch + 1]
                        )
                    )
                )
                self.indexer_last_q_index_fb.append(
                    query_local[index_in_batch + 1] - query_local[index_in_batch]
                )

    def _collect_warmup_topk(self, req_id, req_meta, index_in_batch, query_local):
        if not (
            req_meta.is_last_chunk()
            and req_meta.num_prompt_tokens > SEG_PREFILL_THRESHOLD
        ):
            return
        need_warmup_len = min(req_meta.num_scheduled_tokens, WARMUP_TOPK_LEN)
        self.warmup_topk.append(
            [
                list(
                    range(
                        query_local[index_in_batch + 1] - need_warmup_len,
                        query_local[index_in_batch + 1],
                    )
                ),
                need_warmup_len,
                req_id,
            ]
        )

    def _collect_gsa_tokens(
        self,
        req_id,
        req_meta,
        index_in_batch,
        query_local,
        req_cnt,
        use_tokens_ptrs,
        seq_lens,
        swap_index,
        use_req_ids,
    ) -> int:
        if not (req_meta.is_gsa() and req_meta.is_gsa_init):
            return req_cnt
        req_meta.validate_fixed_q(self.num_spec_tokens)
        if self.is_prefetch_token:
            tmp = req_meta.use_tokens
            req_meta.use_tokens = req_meta.prefetch_use_token
            req_meta.prefetch_use_token = tmp
            self.prefetch_engine.prefetch_engine_c.set_topk_indices(
                req_id, req_meta.prefetch_use_token.cpu
            )
            prefetch_index_list = list(
                range(query_local[index_in_batch], query_local[index_in_batch + 1])
            )
            self.prefetch_topk.append([prefetch_index_list, req_id])
        use_tokens_ptrs.append(req_meta.use_tokens.ptr)
        seq_lens.append(req_meta.get_spase_len())
        swap_index.append(
            [len(self.swap_index), len(self.swap_index) + self.num_spec_tokens]
        )
        use_req_ids.append(req_id)
        self.select_block_index.np[req_cnt] = index_in_batch
        # actual_sparse_lengths（per-req）：swap req 的稀疏窗口是完整的
        # SPA_TOKENS_LEN（上一步保存的 5120 宽表），按 index_in_batch 写 req 域位置。
        # kernel 按 bIdx=req 索引读取，与本写入语义一致。
        self.actual_sparse_lengths.np[:, index_in_batch] = self.sfa_layer_win
        req_cnt += 1
        for i in range(query_local[index_in_batch], query_local[index_in_batch + 1]):
            self.swap_index.append(i)
        return req_cnt

    def _pre_swap_tokens_all(self, use_tokens_ptrs, seq_lens, swap_index, use_req_ids):
        if not use_tokens_ptrs:
            return
        if self.gsa_swap_topk_cpu_ptr is None:
            self.gsa_swap_topk_cpu_ptr = self.gsa_swap_topk.cpu.data_ptr()
            self.gsa_swap_topk_npu_ptr = self.gsa_swap_topk.npu.data_ptr()
            self.log.info(
                f"[GSA] gsa_swap_topk_cpu_ptr {self.gsa_swap_topk_cpu_ptr}"
                f"gsa_swap_topk_npu_ptr {self.gsa_swap_topk_npu_ptr}\n"
            )
        self.prefetch_engine.prefetch_engine_c.pre_swap_tokens(
            use_tokens_ptrs,
            seq_lens,
            swap_index,
            [self.gsa_swap_topk_cpu_ptr, self.gsa_swap_topk_npu_ptr],
            use_req_ids,
            SPA_TOKENS_LEN,
            self.gsa_swap_topk_bs,
            self.num_spec_tokens,
        )

    def _copy_gsa_buffers_to_npu(self, req_cnt) -> tuple[int, int, int]:
        if len(self.swap_index) != 0:
            self.gsa_swap_topk.copy_to_npu(-1)
        self.gsa_swap_index.np[: len(self.swap_index)] = [x for x in self.swap_index]
        index_flattened = [x for sublist in self.prefetch_topk for x in sublist[0]]
        self.gsa_prefetch_index.np[: len(index_flattened)] = index_flattened
        warmup_index = []
        for info in self.warmup_topk:
            warmup_index += info[0]
        self.gsa_warmup_index.np[: len(warmup_index)] = warmup_index
        self.select_block_index.copy_to_npu(req_cnt)
        self.gsa_swap_index.np[len(self.swap_index) :] = self.num_padding_reqs
        self.gsa_swap_index.copy_to_npu(-1)
        self.gsa_prefetch_index.copy_to_npu(self.num_padding_reqs)
        self.gsa_warmup_index.copy_to_npu(len(warmup_index))
        # actual_sparse_lengths（per-req 域）：swap req=SPA_TOKENS_LEN、真实
        # req=DEFAULT_TOPK_LEN、padding req=0（kernel effCount=0 跳过）。req 域
        # 边界为 num_reqs_padded，勿用 token 域的 num_actual_tokens。
        num_reqs_actual = len(self.req_ids_bs)
        self.actual_sparse_lengths.np[:, num_reqs_actual : self.num_reqs_padded] = 0
        self.actual_sparse_lengths.copy_to_npu(-1)
        indexer_len = 0
        if IS_INDEXER_OFFLOAD:
            flattened = [
                x for sublist in self.indexer_last_q_index_tmp for x in sublist
            ]
            self.indexer_last_q_index.np[: len(flattened)] = flattened
            self.indexer_last_q_index.copy_to_npu(self.num_padding_reqs)
            indexer_len = len(flattened)
        return len(index_flattened), len(warmup_index), indexer_len

    def _update_attn_gsa_lens(
        self,
        attn_metadata,
        gsa_prefetch_len,
        gsa_warmup_len,
        indexer_len,
        req_cnt,
    ):
        gsa_swap_len = len(self.swap_index)
        for attn in attn_metadata.values():
            attn.gsa_prefetch_len = gsa_prefetch_len
            attn.gsa_swap_len = gsa_swap_len
            attn.gsa_warmup_len = gsa_warmup_len
            if IS_INDEXER_OFFLOAD:
                attn.indexer_last_query_len = indexer_len
            attn.select_block_index = self.select_block_index.npu[:req_cnt]
            # actual_sparse_lengths（per-req）仅 decode 分支下发（merged topk 的
            # 行含 -1 padding 与 padding req，kernel 按长度跳过）；prefill 两次
            # SFA 的 topk 全宽有效且 swap 子批 bIdx 与全量数组行号不对应，置 None。
            if getattr(attn, "has_prefill", False):
                attn.actual_sparse_lengths = None
            else:
                attn.actual_sparse_lengths = self.actual_sparse_lengths.npu[
                    :, : self.num_reqs_padded
                ]
        self.log.info(
            f"[GSA] gsa_prefetch_len {gsa_prefetch_len} gsa_swap_len {gsa_swap_len}"
            f"gsa_warmup_len {gsa_warmup_len}"
        )

    def get_model_input_all(self, attn_metadata, sched_is_prefetch=None):
        if IS_PERFORMANCE_LOG:
            time_get_status = 0
            time_update_tokens = 0
            time_reset_np = 0
            time_copy_to_npu = 0
            prefetch_req_pre = 0
            start = time.perf_counter()
        self._update_prefetch_status_all(sched_is_prefetch)
        if self.is_prefetch_token and self._mst_kv_check_enabled:
            # 在 scheduler/normal 两种 collect 路径之前统一校验上一轮 prefetch。
            self._mst_verify_prefetch_kv()
        if IS_PERFORMANCE_LOG:
            time_get_status = (time.perf_counter() - start) * 1_000_000
            start = time.perf_counter()
        self._reset_gsa_buffers_all()
        self._init_indexer_offload_all()
        if IS_PERFORMANCE_LOG:
            time_reset_np = (time.perf_counter() - start) * 1_000_000
        req_cnt, prefetch_req_pre, time_update_tokens = (
            self._collect_and_swap_tokens_all()
        )
        if IS_PERFORMANCE_LOG:
            start = time.perf_counter()
        gsa_prefetch_len, gsa_warmup_len, indexer_len = self._copy_gsa_buffers_to_npu(
            req_cnt
        )
        self._update_attn_gsa_lens(
            attn_metadata,
            gsa_prefetch_len,
            gsa_warmup_len,
            indexer_len,
            req_cnt,
        )
        if IS_PERFORMANCE_LOG:
            time_copy_to_npu = (time.perf_counter() - start) * 1_000_000
            self.log.info(
                f"[GSA Time] get_model_input_all for rank {self.rank} is_prefetch {self.is_prefetch_token}"
                f"time_get_status {time_get_status} time_update_tokens {time_update_tokens}"
                f"time_reset_np {time_reset_np} time_copy_to_npu {time_copy_to_npu}"
                f"prefetch_req_pre {prefetch_req_pre}"
            )

    # @time_us
    def attention_finished(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_output: torch.Tensor,
        layer_name: str,
        forward_context: ForwardContext,
        phase: Optional[str] = None,
        *,
        has_indexer: Optional[bool] = True,
        use_li_c8: Optional[bool] = False,
    ) -> None:
        if not IS_OPEN_GSA or not self.is_pd_mix:
            return
        if IS_PERFORMANCE_LOG:
            start = time.perf_counter()
        layer_id = int(layer_name.split(".")[2])
        if layer_id >= self.layer_num:
            return
        if not has_indexer or self.indexer_pc_dump_num <= 0:
            return
        self._dump_indexer_blocks(layer_id, use_li_c8)

    def _dump_indexer_blocks(self, layer_id: int, use_li_c8: bool):
        """本步 dump 的 indexer 块 gather 到临时区、scatter 回填 kv_caches。"""
        use_li_c8 = bool(use_li_c8) and self.enable_sparse_li_c8
        if use_li_c8:
            indexer_tmp = self.indexer_pc_dump_tmp_c8
        else:
            indexer_tmp = self.indexer_pc_dump_tmp
        torch.ops._C_gsa.gsa_gather_copy(
            indexer_tmp[: self.indexer_pc_dump_num].view(-1, self.block_size * 128),
            self.indexer_k_cache_sparse[layer_id].view(-1, self.block_size * 128),
            self.indexer_pc_dump_index.npu[1][: self.indexer_pc_dump_num]
            .view(-1, 1)
            .expand((self.indexer_pc_dump_num, self.block_size * 128)),
        )
        torch.ops._C_gsa.gsa_scatter_copy(
            self.kv_caches[layer_id][2].view(-1, self.block_size * 128),
            indexer_tmp[: self.indexer_pc_dump_num].view(-1, self.block_size * 128),
            self.indexer_pc_dump_index.npu[0][: self.indexer_pc_dump_num]
            .view(-1, 1)
            .expand((self.indexer_pc_dump_num, self.block_size * 128)),
        )
        if use_li_c8:
            torch.ops._C_gsa.gsa_gather_copy(
                self.indexer_pc_dump_scale_tmp[: self.indexer_pc_dump_num].view(
                    -1, self.block_size
                ),
                self.indexer_scale[layer_id].view(-1, self.block_size),
                self.indexer_pc_dump_index.npu[1][: self.indexer_pc_dump_num]
                .view(-1, 1)
                .expand((self.indexer_pc_dump_num, self.block_size)),
            )
            torch.ops._C_gsa.gsa_scatter_copy(
                self.kv_caches[layer_id][3].view(-1, self.block_size),
                self.indexer_pc_dump_scale_tmp[: self.indexer_pc_dump_num].view(
                    -1, self.block_size
                ),
                self.indexer_pc_dump_index.npu[0][: self.indexer_pc_dump_num]
                .view(-1, 1)
                .expand((self.indexer_pc_dump_num, self.block_size)),
            )

    # @time_us
    def last_chunk_init(self, req_meta, layer_id, req_id, flush=True):
        engine = self.prefetch_engine.prefetch_engine_c
        if flush:
            engine.set_tokens_map(
                layer_id,
                req_id,
                req_meta.topk_buf_tmp[self.topk_layer_map[layer_id]],
                req_meta.blocks[:-1],
                req_meta.num_prompt_tokens,
                req_meta.slab_host_slot,
                self.topk_layer_info[layer_id] == layer_id,
            )
        else:
            engine.prepare_tokens_map(
                layer_id,
                req_id,
                req_meta.topk_buf_tmp[self.topk_layer_map[layer_id]],
                req_meta.blocks[:-1],
                req_meta.num_prompt_tokens,
                req_meta.slab_host_slot,
                self.topk_layer_info[layer_id] == layer_id,
            )

    def last_chunk_init_batch(self, req_meta, req_id):
        if not IS_LAST_CHUNK_BATCH:
            for layer_id in range(self.layer_num):
                self.last_chunk_init(req_meta, layer_id, req_id, flush=True)
            return
        engine = self.prefetch_engine.prefetch_engine_c
        for layer_id in range(self.layer_num):
            self.last_chunk_init(req_meta, layer_id, req_id, flush=False)
        engine.flush_tokens_map(req_id)

    # @time_us
    def build_gsa_metadata(
        self, scheduler_output: SchedulerOutput, requests, input_batch
    ) -> GSAMetaData:
        gsa_meta = GSAMetaData(self._vllm_config, self.topk_layer_num)
        gsa_meta.gsa_stats = self.gsa_stats
        for req_id in scheduler_output.preempted_req_ids:
            self._release_preempted_gsa_stats(req_id)
            while self.prefetch_engine.prefetch_engine_c.get_prefetch_status():
                self.prefetch_engine.prefetch_engine_c.wait_prefetch_idle(1000)
            if IS_INDEXER_OFFLOAD:
                while self.prefetch_engine.prefetch_engine_c.get_indexer_status():
                    self.prefetch_engine.prefetch_engine_c.wait_indexer_idle(1000)
            self.prefetch_engine.del_finish_meta(req_id)
            self._block_hash_injected_reqs.discard(req_id)
            self.preempt_req_output_tokens[req_id] = len(
                requests[req_id].output_token_ids
            )
        self.model_input = gsa_meta.get_model_input(
            scheduler_output,
            self.prefetch_engine.max_block_len,
            requests,
            input_batch,
            self.prefetch_engine,
            self.preempt_req_output_tokens,
            getattr(scheduler_output, "req_block_hashes", None),
        )
        self.gsa_stats = gsa_meta.gsa_stats
        return gsa_meta

    def _release_preempted_gsa_stats(self, req_id):
        self._mst_kv_snapshots.pop(req_id, None)
        if req_id not in self.gsa_stats:
            return
        stats = self.gsa_stats.pop(req_id)
        if self.rank == 0:
            self.log.info(f"[GSA] preempted_req_ids {req_id}")
            if IS_INDEXER_OFFLOAD:
                self.gsa_cpu_shared_pool.free(stats.slab_host_slot)
            self.indexer_cpu_shared_pool.free(stats.indexer_slab_host_slot)
        self.gsa_preempt_shared_pool.free(stats.req_dump_blocks)
        self.update_slot_num()

    # @time_us
    def execute_begin(self, scheduler_output: SchedulerOutput, attn_metadata):
        """每步推理前的 GSA 预取准备：注入 store、处理请求、同步块表、构造输入"""
        if not IS_OPEN_GSA or not self.is_decode_node:
            return
        if IS_PERFORMANCE_LOG:
            start_total = time.perf_counter()
        self.prefetch_engine.step_time += 1
        sched_indexer_slots = getattr(scheduler_output, "req_indexer_slots", None)
        batch_size = len(scheduler_output.num_scheduled_tokens.items())
        req_ids = [0] * batch_size
        add_blocks = [None] * batch_size
        new_blocks_len = [None] * batch_size
        indexer_add_blocks = [None] * batch_size
        indexer_new_blocks_len = [None] * batch_size
        for req_id, _ in scheduler_output.num_scheduled_tokens.items():
            self._process_scheduled_req(
                req_id,
                req_ids,
                add_blocks,
                new_blocks_len,
                indexer_add_blocks,
                indexer_new_blocks_len,
                sched_indexer_slots,
            )
        self._sync_block_tables(
            req_ids,
            add_blocks,
            new_blocks_len,
            indexer_add_blocks,
            indexer_new_blocks_len,
            indexer_from_scheduler=sched_indexer_slots is not None,
        )
        self.req_ids_bs = req_ids
        self._sched_collect_meta = getattr(scheduler_output, "gsa_collect_meta", None)
        self.gsa_stats = self.gsa_metadata.gsa_stats
        attn = next(iter(attn_metadata.values()))
        self.num_padding_reqs = getattr(attn, "num_input_tokens", getattr(attn, "num_actual_tokens", 0))
        self._resolve_batch_dims(attn, req_ids)
        self.get_model_input_all(attn_metadata, getattr(scheduler_output, "gsa_is_prefetch_token", None))
        self.get_dsa_input(attn_metadata)
        if IS_PERFORMANCE_LOG:
            time_total = (time.perf_counter() - start_total) * 1_000_000
            self.log.info(f"[GSA Time] execute_begin time_total {time_total}")

    def _resolve_batch_dims(self, attn, req_ids: list):
        """解析本步 token 域/req 域的批维度（图模式 padding 语义见注释）。"""
        # num_actual_tokens: 真实调度 token 数（不含图模式 padding）。token 域，
        # 供 token 域 buffer（gsa_swap_index 等）参考；actual_sparse_lengths 是
        # req 域，padding 边界用下面的 num_reqs_padded，勿混用。
        self.num_actual_tokens = getattr(
            attn, "num_actual_tokens", getattr(attn, "num_input_tokens", 0)
        )
        # num_reqs_padded: kernel batchSize = len(actual_seq_lengths_query) =
        # len(cum_query_lens)（req 域，图模式含 pad 到 capture size 的空 req）。
        # actual_sparse_lengths 按此长度切片下发。
        cum_query_lens = getattr(attn, "cum_query_lens", None)
        if cum_query_lens is not None:
            self.num_reqs_padded = int(cum_query_lens.shape[0])
        else:
            self.num_reqs_padded = len(req_ids)

    def _process_scheduled_req(
        self,
        req_id: int,
        req_ids: list,
        add_blocks: list,
        new_blocks_len: list,
        indexer_add_blocks: list,
        indexer_new_blocks_len: list,
        sched_indexer_slots=None,
    ):
        """处理单个调度请求：GSA 初始化、索引登记、块长计算与共享内存分配"""
        req_meta = self.gsa_metadata.gsa_stats[req_id]
        if self.get_num_output_tokens(req_id) == 1 and req_meta.is_gsa():
            if IS_PERFORMANCE_LOG:
                start_total = time.perf_counter()
            self._apply_prefetch_to_req(req_id, req_meta)
            if IS_PERFORMANCE_LOG:
                time_total = (time.perf_counter() - start_total) * 1_000_000
                self.log.info(f"[GSA Time] last chunk time {time_total}")
        req_in_batch = req_meta.index_in_batch
        req_ids[req_in_batch] = req_id
        block_len = max(0, self._calc_new_block_len(req_meta))
        add_blocks[req_in_batch] = []
        new_blocks_len[req_in_batch] = 0
        indexer_add_blocks[req_in_batch] = []
        indexer_new_blocks_len[req_in_batch] = 0
        if block_len > 0:
            self._alloc_new_blocks(
                req_meta,
                req_in_batch,
                block_len,
                add_blocks,
                new_blocks_len,
                indexer_add_blocks,
                indexer_new_blocks_len,
                sched_indexer_slots,
            )
        req_meta.add_blocks_len = block_len

    def _apply_prefetch_to_req(self, req_id: int, req_meta):
        """首个 decode step：下发预取 topk，重建 last chunk，切换 use_tokens。"""
        self.prefetch_engine.prefetch_engine_c.set_topk_indices(
            req_id, req_meta.prefetch_use_token.cpu
        )
        self.last_chunk_init_batch(req_meta, req_id)
        req_meta.use_tokens.np[:] = req_meta.prefetch_use_token.cpu
        req_meta.last_step = self.prefetch_engine.step_time - 1
        req_meta.prefetch_topk_step = self.prefetch_engine.step_time - 1
        req_meta.is_gsa_init = True

    def _calc_new_block_len(self, req_meta) -> int:
        """本步新增块数：序列块数减去已登记的 slab/共享内存块数。"""
        if IS_INDEXER_OFFLOAD and req_meta.num_prompt_tokens > SEG_PREFILL_THRESHOLD:
            return math.ceil(req_meta.get_seq_len() / self.block_size) - len(
                req_meta.slab_host_slot
            )
        return math.ceil(req_meta.get_seq_len() / self.block_size) - len(
            req_meta.indexer_slab_host_slot
        )

    def _alloc_new_blocks(
        self,
        req_meta,
        req_in_batch: int,
        block_len: int,
        add_blocks: list,
        new_blocks_len: list,
        indexer_add_blocks: list,
        indexer_new_blocks_len: list,
        sched_indexer_slots=None,
    ):
        """从共享内存池分配 block_len 个新块（KV slab 与 indexer 各一套）。"""
        if IS_INDEXER_OFFLOAD and req_meta.num_prompt_tokens > SEG_PREFILL_THRESHOLD:
            if self.rank == 0:
                req_meta.new_block_id = self.gsa_cpu_shared_pool.allocate(block_len)
                req_meta.slab_host_slot += req_meta.new_block_id
                add_blocks[req_in_batch] = [x for x in req_meta.new_block_id]
            new_blocks_len[req_in_batch] = block_len
            req_meta.new_block_id = [1]
        sched_slots = (
            sched_indexer_slots.get(req_meta.req_id)
            if sched_indexer_slots is not None
            else None
        )
        if sched_slots is not None:
            req_meta.indexer_slab_host_slot += list(sched_slots)
            indexer_add_blocks[req_in_batch] = list(sched_slots)
            if self.rank == 0:
                self.indexer_cpu_shared_pool.reserve(sched_slots)
        elif self.rank == 0:
            new_indexer_id = self.indexer_cpu_shared_pool.allocate(block_len)
            req_meta.indexer_slab_host_slot += new_indexer_id
            indexer_add_blocks[req_in_batch] = [x for x in new_indexer_id]
        indexer_new_blocks_len[req_in_batch] = block_len

    def _sync_block_tables(
        self,
        req_ids: list,
        add_blocks: list,
        new_blocks_len: list,
        indexer_add_blocks: list,
        indexer_new_blocks_len: list,
        indexer_from_scheduler: bool = False,
    ):
        """共享内存块表双向同步：rank0 写入，其余 rank 读取并应用到请求元数据"""
        if IS_INDEXER_OFFLOAD:
            if self.rank == 0:
                self.block_table_sm.write_add_block(add_blocks)
            else:
                add_blocks = self.block_table_sm.read_add_block(new_blocks_len)
                if add_blocks is not None:
                    self._apply_add_blocks(
                        req_ids, add_blocks, new_blocks_len, is_indexer=False
                    )

        if indexer_from_scheduler:
            return

        if self.rank == 0:
            self.indexer_block_table_sm.write_add_block(indexer_add_blocks)
        else:
            indexer_blocks = self.indexer_block_table_sm.read_add_block(
                indexer_new_blocks_len
            )
            if indexer_blocks is not None:
                self._apply_add_blocks(
                    req_ids, indexer_blocks, indexer_new_blocks_len, is_indexer=True
                )

    def _apply_add_blocks(self, req_ids, add_blocks, new_blocks_len, is_indexer):
        for index_in_batch, req_id in enumerate(req_ids):
            if new_blocks_len[index_in_batch] == 0:
                continue
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            if is_indexer:
                req_meta.indexer_slab_host_slot += add_blocks[index_in_batch]
            else:
                req_meta.slab_host_slot += add_blocks[index_in_batch]

    def init_dsa_data(self, model_runner):
        model_runner.gsa_swap_topk = self.gsa_swap_topk
        model_runner.gsa_prefetch_topk = self.gsa_prefetch_topk
        model_runner.gsa_warmup_topk = self.gsa_warmup_topk

        model_runner.gsa_swap_index = self.gsa_swap_index
        model_runner.gsa_prefetch_index = self.gsa_prefetch_index
        model_runner.gsa_warmup_index = self.gsa_warmup_index
        model_runner.actual_sparse_lengths = self.actual_sparse_lengths

        model_runner.dsa_slot_mapping = self.dsa_slot_mapping
        model_runner.dsa_block_table = self.dsa_block_table
        model_runner.dsa_seq_len = self.dsa_seq_len
        model_runner.gsa_prefill_query = self.gsa_prefill_query
        model_runner.gsa_topk_win_tmp = self.gsa_topk_win_tmp

        if IS_INDEXER_OFFLOAD:
            model_runner.indexer_last_query = self.indexer_last_query
            model_runner.indexer_last_q_index = self.indexer_last_q_index
            model_runner.indexer_last_weight = self.indexer_last_weight

        if self.log.is_info_enabled:
            self.log.info(
                f"[GSA] init dsa data successfully!! gsa_swap_index id {id(model_runner.gsa_swap_topk.npu)}\n"
            )

    # @time_us
    def cal_indexer_k_repr_mean_prefill(self):
        if not IS_INDEXER_OFFLOAD:
            return
        req_ids_bs = self.need_cal_k_mean
        indexer_new_block = [None] * len(req_ids_bs)
        indexer_new_block_len = [None] * len(req_ids_bs)
        for index, req_id in enumerate(req_ids_bs):
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            indexer_new_block[index] = []
            indexer_new_block_len[index] = 0
            self._cal_one_req_indexer_mean(
                req_meta, index, indexer_new_block, indexer_new_block_len
            )
        if self.rank == 0:
            self.indexer_block_table_sm.write_add_block(indexer_new_block)
        else:
            add_blocks = self.indexer_block_table_sm.read_add_block(
                indexer_new_block_len
            )
            self._apply_indexer_add_blocks(
                req_ids_bs, add_blocks, indexer_new_block_len
            )

    def _cal_one_req_indexer_mean(
        self, req_meta, index, indexer_new_block, indexer_new_block_len
    ):
        if not req_meta.is_last_chunk():
            return
        for layer_id in range(self.layer_num):
            if self.kv_caches[layer_id] is None:
                continue
            # fp8 输入上 torch.mean 不可用（A5 li_c8 cache 为 fp8），先 cast
            # fp32 再求均值；结果回落 cache dtype 存储。对 int8/bf16 无损。
            self.indexer_k_repr[layer_id][req_meta.slab_host_slot] = torch.mean(
                self.indexer_k_cache_sparse[layer_id][
                    req_meta.indexer_slab_host_slot
                ].to(torch.float32),
                dim=1,
                keepdim=True,
            ).to(self.li_c8_k_dtype)
        if self.rank == 0:
            self.indexer_cpu_shared_pool.free(req_meta.indexer_slab_host_slot)
            req_meta.indexer_slab_host_slot = self.indexer_cpu_shared_pool.allocate(
                math.ceil(req_meta.prompt_sparse_len * INDEXER_PREFETCH_RATIO) + 1
            )
            indexer_new_block[index] = [x for x in req_meta.indexer_slab_host_slot]
        indexer_new_block_len[index] = (
            math.ceil(req_meta.prompt_sparse_len * INDEXER_PREFETCH_RATIO) + 1
        )

    def _apply_indexer_add_blocks(self, req_ids_bs, add_blocks, indexer_new_block_len):
        if add_blocks is None:
            return
        for index, req_id in enumerate(req_ids_bs):
            if indexer_new_block_len[index] == 0:
                continue
            self.gsa_metadata.gsa_stats[req_id].indexer_slab_host_slot = [
                x for x in add_blocks[index]
            ]

    def cal_indexer_k_repr_mean_decode(self, rec_result=None):
        if not IS_INDEXER_OFFLOAD:
            return
        include_masks = []
        exclude_masks = []
        repre_slot_mappings = []

        req_ids_bs = self.need_cal_k_mean

        self.max_topk_len = []
        for req_id in self.need_indexer_sparse_reqs:
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            include_masks.append(req_meta.include_mask)
            exclude_masks.append(req_meta.exclude_mask)
            repre_slot_mappings.append(
                req_meta.slab_host_slot[: req_meta.prompt_block_len]
            )
            if req_meta.is_last_chunk():
                self.max_topk_len.append(
                    math.ceil(req_meta.prompt_sparse_len * INDEXER_PREFETCH_RATIO)
                )
            else:
                self.max_topk_len.append(req_meta.prompt_sparse_len)

        self.include_masks = make_tensor_with_pad(
            include_masks, pad=False, dtype=torch.uint8, device=self.device
        )
        self.exclude_masks = make_tensor_with_pad(
            exclude_masks, pad=True, dtype=torch.uint8, device=self.device
        )
        self.repre_slot_mappings = make_tensor_with_pad(
            repre_slot_mappings, pad=0, dtype=torch.int32, device=self.device
        )

        if self.log.is_info_enabled:
            self.log.info(
                f"[GSA] step {self.prefetch_engine.step_time} sparse len all {self.max_topk_len}\n"
            )

    # @time_us
    def cal_indexer_topk_blocks(self, rec_result=None):
        if not IS_INDEXER_OFFLOAD:
            return
        hidden_size = 128
        bs = len(self.need_indexer_sparse_bs)
        if bs == 0:
            return

        if self.num_spec_tokens != 1 and rec_result is not None:
            last_q_index_fb = list(accumulate(self.indexer_last_q_index_fb))
            # 被拒请求 rec_result=-1（哨兵），参与列索引会负下标回绕取错 query；
            # 钳到 0 = 该请求首个候选位置，优雅降级。
            result = [max(rec_result[i], 0) for i in self.need_indexer_sparse_bs]
            index_list = []
            result_num = len(result)
            for i in range(result_num):
                index_list.append(last_q_index_fb[i] + result[i])
        else:
            index_list = list(range(len(self.need_indexer_sparse_bs)))

        indexer_key_repr = self.indexer_k_repr  # layer, t_b_n, 1, 1, 128
        # fp8 上 einsum/relu/topk 均不可用（A5 li_c8 buffer 为 fp8），打分路径
        # 统一 cast fp32；int8/bf16 数值无损（int8 点积和 < 2^24，fp32 精确）。
        indexer_q = self.indexer_last_query.npu[:, index_list].to(torch.float32)
        # layer, bs, 64, 128
        indexer_w = self.indexer_last_weight.npu[:, index_list].to(torch.float32)
        # layer, bs, 64
        curr_key_repr = (
            indexer_key_repr[:, self.repre_slot_mappings.flatten()]
            .view(self.layer_num, bs, -1, hidden_size)
            .to(torch.float32)
        )  # layer, bs, max_blk_num, 128
        indexer_q_k = torch.einsum(
            "lbik,lbjk->lbij", indexer_q, curr_key_repr
        )  # layer, bs, 64, max_blk_num
        relu_indexer_q_k = torch.relu(indexer_q_k)
        score_blks_indexer = torch.einsum(
            "lbi,lbij->lbj", indexer_w, relu_indexer_q_k
        )  # layer, bs, max_blk_num

        score_blks_indexer.masked_fill_(self.include_masks == 1, float("inf"))
        score_blks_indexer.masked_fill_(self.exclude_masks == 1, float("-inf"))
        _, topk_indices = torch.topk(
            score_blks_indexer, k=max(self.max_topk_len), dim=-1
        )  # layer indices: (bs, k)

        sorted_topk_indices_cpu = topk_indices.cpu()
        for index, req_id in enumerate(self.need_indexer_sparse_reqs):  # todo顺序
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            req_meta.indexer_topk_blocks[:, : self.max_topk_len[index]] = (
                sorted_topk_indices_cpu[:, index, : self.max_topk_len[index]]
            )

    def set_indexer_topk_blocks_prefill(self):
        if not IS_INDEXER_OFFLOAD:
            return
        if len(self.need_indexer_sparse_reqs) == 0:
            return

        for req_id in self.need_indexer_sparse_reqs:
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            if not req_meta.is_last_chunk():
                continue

            remain_idx = req_meta.indexer_topk_blocks[
                :, : req_meta.prompt_sparse_len
            ].tolist()
            remain_idx = [sorted(x) for x in remain_idx]
            prefetch_idx = req_meta.indexer_topk_blocks[
                :,
                req_meta.prompt_sparse_len : math.ceil(
                    req_meta.prompt_sparse_len * INDEXER_PREFETCH_RATIO
                ),
            ].tolist()
            last_block_idx = len(req_meta.slab_host_slot) - 1
            last_slot = req_meta.indexer_slab_host_slot[-1]

            req_meta.indexer_device_slot_status = [
                prefetch_idx[x] + remain_idx[x] + [last_block_idx]
                for x in range(self.layer_num)
            ]
            self.prefetch_engine.prefetch_engine_c.set_indexer_map(
                req_id,
                req_meta.indexer_slab_host_slot,
                remain_idx,
                prefetch_idx,
                req_meta.slab_host_slot,
                req_meta.prefetch_indexer_block_tables_cpu,
            )

            req_meta.prefetch_indexer_block_tables[:, req_meta.prompt_sparse_len] = (
                last_slot
            )
            self.prefetch_engine.prefetch_engine_c.indexer_init_load(
                [req_meta.indexer_slab_host_slot] * self.layer_num,
                req_meta.indexer_device_slot_status,
                req_id,
            )
            req_meta.indexer_block_tables_cpu.copy_(
                req_meta.prefetch_indexer_block_tables_cpu
            )
            req_meta.is_indexer_init = True

    # @time_us
    def set_indexer_topk_blocks_decode(self):
        if not IS_INDEXER_OFFLOAD:
            return
        if len(self.need_indexer_sparse_reqs) == 0:
            return
        topk_lens_input = []
        req_id_list = []
        topk_lists = []
        swap_block_table = []
        add_blocks = []

        is_indexer_load = self.prefetch_engine.prefetch_engine_c.get_indexer_status()

        for req_id in self.need_indexer_sparse_reqs:
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            if req_meta.is_last_chunk():
                pass
            elif not is_indexer_load:
                topk_lens_input.append(req_meta.prompt_sparse_len)
                req_id_list.append(req_id)
                topk_lists.append(
                    req_meta.indexer_topk_blocks_cpu[:, : req_meta.prompt_sparse_len]
                )
                req_meta.indexer_block_tables[:, : req_meta.prompt_sparse_len] = (
                    req_meta.prefetch_indexer_block_tables_cpu[
                        :, : req_meta.prompt_sparse_len
                    ]
                )
        if len(req_id_list) == 0:
            return

        self.prefetch_engine.prefetch_engine_c.submit_task_indexer(
            topk_lens_input, req_id_list, topk_lists, self.prefetch_engine.step_time
        )

    def update_slot_num(self):
        if self.rank == 0:
            if IS_INDEXER_OFFLOAD:
                k_num = self.gsa_cpu_shared_pool.get_free_num()
            else:
                k_num = 0
            i_num = self.indexer_cpu_shared_pool.get_free_num()
            self.slots_num_manager.update_num(i_num, k_num)

    def _warmup_dump_blocks(self):
        if IS_PERFORMANCE_LOG:
            start = time.perf_counter()
        start_offset = 0
        for _, warmup_info in enumerate(self.warmup_topk):
            req_id = warmup_info[2]
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            req_meta.topk_buf_tmp = self.gsa_warmup_topk.cpu[
                :, start_offset : start_offset + warmup_info[1]
            ]
            start_offset += warmup_info[1]
            vllm_blocks = self._get_vllm_blocks(req_meta)
            req_meta.req_dump_blocks = self.gsa_preempt_shared_pool.allocate(
                req_meta.non_ucm_block_count
            )
            preempt_kv_block = vllm_blocks[-1 * req_meta.non_ucm_block_count :]
            preempt_indexer_block = req_meta.indexer_slab_host_slot[
                -1 * req_meta.non_ucm_block_count :
            ]
            self._copy_preempt_kv_blocks(
                req_meta, preempt_kv_block, preempt_indexer_block
            )
            first_non_ucm_block = req_meta.original_prompt_block_len
            non_ucm_block_idxs = list(
                range(
                    first_non_ucm_block,
                    first_non_ucm_block + req_meta.non_ucm_block_count,
                )
            )
            self._inject_block_hashes(
                req_id,
                non_ucm_block_idxs,
                req_meta.req_dump_blocks,
                inject_indexer=(req_meta.num_prompt_tokens > INDEXER_PREFETCH_TOKENS),
            )
        if IS_PERFORMANCE_LOG:
            return (time.perf_counter() - start) * 1_000_000
        return 0

    def _mst_gather_cache_blocks(self, cache, blocks, req_id, layer_id, tensor_name):
        """按物理块展开 cache 为 token 维在前的张量，并校验块索引。"""
        if cache.ndim < 2 or cache.shape[1] != self.block_size:
            raise RuntimeError(
                f"[GSA KV MST] invalid {tensor_name} cache shape: req_id={req_id} "
                f"layer={layer_id} shape={tuple(cache.shape)} block_size={self.block_size}"
            )
        block_ids = [int(block) for block in blocks]
        if not block_ids or any(
            block < 0 or block >= cache.shape[0] for block in block_ids
        ):
            raise RuntimeError(
                f"[GSA KV MST] invalid {tensor_name} block table: req_id={req_id} "
                f"layer={layer_id} blocks={block_ids} cache_blocks={cache.shape[0]}"
            )
        indices = torch.tensor(block_ids, dtype=torch.long, device=cache.device)
        selected = cache.index_select(0, indices)
        return selected.reshape((-1,) + tuple(selected.shape[2:]))

    def _mst_capture_warmup_kv(self):
        """在 prefill 最后一块落盘前保存请求全量 prompt K/V 的独立 CPU 副本。"""
        for warmup_info in self.warmup_topk:
            req_id = warmup_info[2]
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            num_tokens = req_meta.num_prompt_tokens
            num_blocks = math.ceil(num_tokens / self.block_size)
            # _get_vllm_blocks 会裁掉 MTP lookahead；只取 prompt 实际覆盖的块。
            blocks = list(self._get_vllm_blocks(req_meta))[:num_blocks]
            if len(blocks) != num_blocks:
                raise RuntimeError(
                    f"[GSA KV MST] prompt block table too short: req_id={req_id} "
                    f"need={num_blocks} actual={len(blocks)}"
                )
            layers = [None] * self.layer_num
            cpu_bytes = 0
            for layer_id in range(self.layer_num):
                kv_cache = self.kv_caches[layer_id]
                if kv_cache is None:
                    continue
                saved = []
                for tensor_id, tensor_name in ((0, "K"), (1, "V")):
                    if tensor_id == 1 and self.enable_sparse_sfa_c8:
                        saved.append(None)
                        continue
                    flat = self._mst_gather_cache_blocks(
                        kv_cache[tensor_id], blocks, req_id, layer_id, tensor_name
                    )
                    # copy=True 对 CPU-only UT 同样保证与原始 cache 完全脱钩。
                    snapshot = flat[:num_tokens].to(device="cpu", copy=True).contiguous()
                    saved.append(snapshot)
                    cpu_bytes += snapshot.numel() * snapshot.element_size()
                layers[layer_id] = tuple(saved)
            self._mst_kv_snapshots[req_id] = layers
            self.log.info(
                f"[GSA KV MST] captured req_id={req_id} prompt_tokens={num_tokens} "
                f"blocks={num_blocks} cpu_bytes={cpu_bytes}"
            )

    def _mst_verify_prefetch_kv(self):
        """prefetch 完成后按 token slot→global 映射校验稀疏 KV。"""
        active = []
        for req_id in self.req_ids_bs:
            req_meta = self.gsa_metadata.gsa_stats.get(req_id)
            if req_meta is None or not req_meta.is_gsa() or not req_meta.is_gsa_init:
                continue
            layers = self._mst_kv_snapshots.get(req_id)
            if layers is None:
                raise RuntimeError(
                    f"[GSA KV MST] missing warmup snapshot: req_id={req_id}; "
                    "enable UCM_GSA_KVCACHE_MST before prefill warmup"
                )
            active.append((req_id, req_meta, layers))
        if not active:
            return

        # mIsPrefetchRunning 只表示 worker 生命周期；这里还需等待 scatter 写入可见。
        torch.npu.synchronize()
        engine = self.prefetch_engine.prefetch_engine_c
        for req_id, req_meta, layers in active:
            mappings = {}
            checked_layers = 0
            compared_tokens = 0
            skipped_slots = 0
            for layer_id in range(self.layer_num):
                kv_cache = self.kv_caches[layer_id]
                if kv_cache is None:
                    continue
                if layer_id >= len(layers) or layers[layer_id] is None:
                    raise RuntimeError(
                        f"[GSA KV MST] missing layer snapshot: req_id={req_id} layer={layer_id}"
                    )
                if layer_id >= len(self.topk_layer_map):
                    raise RuntimeError(
                        f"[GSA KV MST] missing topk layer map: req_id={req_id} layer={layer_id}"
                    )
                topk_index = self.topk_layer_map[layer_id]
                if topk_index not in mappings:
                    mapping = engine.get_slot_to_global(req_id, topk_index)
                    if not mapping:
                        raise RuntimeError(
                            f"[GSA KV MST] empty slot mapping: req_id={req_id} "
                            f"layer={layer_id} topk_index={topk_index}"
                        )
                    mappings[topk_index] = mapping
                compared, skipped = self._mst_verify_layer_kv(
                    req_id,
                    layer_id,
                    req_meta.blocks,
                    mappings[topk_index],
                    layers[layer_id],
                )
                checked_layers += 1
                compared_tokens += compared
                skipped_slots += skipped
            self.log.info(
                f"[GSA KV MST] PASS req_id={req_id} layers={checked_layers} "
                f"token_layers={compared_tokens} skipped_slots={skipped_slots}"
            )

    def _mst_verify_layer_kv(self, req_id, layer_id, blocks, slot_to_global, saved):
        if len(slot_to_global) % self.block_size != 0:
            raise RuntimeError(
                f"[GSA KV MST] unaligned slot mapping: req_id={req_id} layer={layer_id} "
                f"mapping_slots={len(slot_to_global)} block_size={self.block_size}"
            )
        sparse_block_count = len(slot_to_global) // self.block_size
        blocks = list(blocks)
        if len(blocks) < sparse_block_count:
            raise RuntimeError(
                f"[GSA KV MST] sparse block table too short: req_id={req_id} layer={layer_id} "
                f"need={sparse_block_count} actual={len(blocks)}"
            )
        sparse_blocks = blocks[:sparse_block_count]
        global_ids = torch.tensor(slot_to_global, dtype=torch.long)
        valid = (global_ids >= 0) & (global_ids < saved[0].shape[0])
        valid_slots = valid.nonzero(as_tuple=False).flatten()
        skipped = len(slot_to_global) - int(valid_slots.numel())
        if valid_slots.numel() == 0:
            return 0, skipped

        expected_ids = global_ids.index_select(0, valid_slots)
        for tensor_id, tensor_name in ((0, "K"), (1, "V")):
            expected_all = saved[tensor_id]
            if expected_all is None:
                continue
            flat = self._mst_gather_cache_blocks(
                self.kv_caches[layer_id][tensor_id],
                sparse_blocks,
                req_id,
                layer_id,
                tensor_name,
            )
            actual = flat.index_select(
                0, valid_slots.to(device=flat.device)
            ).cpu()
            expected = expected_all.index_select(0, expected_ids)
            self._mst_assert_kv_equal(
                actual,
                expected,
                req_id,
                layer_id,
                tensor_name,
                valid_slots,
                global_ids,
            )
        return int(valid_slots.numel()), skipped

    def _mst_assert_kv_equal(
        self, actual, expected, req_id, layer_id, tensor_name, valid_slots, global_ids
    ):
        if actual.dtype != expected.dtype or actual.shape != expected.shape:
            raise RuntimeError(
                f"[GSA KV MST] {tensor_name} metadata mismatch: req_id={req_id} "
                f"layer={layer_id} actual_shape={tuple(actual.shape)} "
                f"expected_shape={tuple(expected.shape)} actual_dtype={actual.dtype} "
                f"expected_dtype={expected.dtype}"
            )
        # 按位比较支持 bf16/fp8，且相同 NaN 位型不会被误判为数值不等。
        actual_bytes = actual.contiguous().view(torch.uint8)
        expected_bytes = expected.contiguous().view(torch.uint8)
        if torch.equal(actual_bytes, expected_bytes):
            return
        token_bytes = actual_bytes.reshape(actual.shape[0], -1)
        expected_token_bytes = expected_bytes.reshape(expected.shape[0], -1)
        bad_tokens = (token_bytes != expected_token_bytes).any(dim=1).nonzero(
            as_tuple=False
        ).flatten()
        first = int(bad_tokens[0])
        sparse_slot = int(valid_slots[first])
        global_token = int(global_ids[sparse_slot])
        raise RuntimeError(
            f"[GSA KV MST] {tensor_name} mismatch: req_id={req_id} layer={layer_id} "
            f"mismatch_tokens={bad_tokens.numel()} first_sparse_slot={sparse_slot} "
            f"global_token={global_token} "
            f"sparse_block={sparse_slot // self.block_size} "
            f"token_offset={sparse_slot % self.block_size}"
        )

    def _get_vllm_blocks(self, req_meta):
        if IS_INDEXER_OFFLOAD:
            slot_len = len(req_meta.slab_host_slot)
        else:
            slot_len = len(req_meta.indexer_slab_host_slot)
        if self.num_spec_tokens != 1 and len(req_meta.blocks) > slot_len:
            return req_meta.blocks[:-1]
        return req_meta.blocks

    def _copy_preempt_kv_blocks(
        self, req_meta, preempt_kv_block, preempt_indexer_block
    ):
        for layer_id in range(self.layer_num):
            if self.kv_caches[layer_id] is None:
                continue
            for block_count in range(req_meta.non_ucm_block_count):
                dump_block = req_meta.req_dump_blocks[block_count]
                self._slab_preempt_k[dump_block][layer_id].copy_(
                    self.kv_caches[layer_id][0][preempt_kv_block[block_count]]
                )
                if not self.enable_sparse_sfa_c8:
                    self._slab_preempt_v[dump_block][layer_id].copy_(
                        self.kv_caches[layer_id][1][preempt_kv_block[block_count]]
                    )
                if IS_INDEXER_OFFLOAD and preempt_indexer_block is not None:
                    indexer_cache = self.indexer_k_cache_sparse[layer_id]
                    if indexer_cache is None:
                        continue
                    self.indexer_cache_preempt[dump_block][layer_id].copy_(
                       indexer_cache[preempt_indexer_block[block_count]]
                    )

    def warmup(self):
        if not IS_OPEN_GSA or not self.is_decode_node:
            return
        if len(self.warmup_topk) == 0:
            return
        if IS_PERFORMANCE_LOG:
            time_warm_up_copy = 0
            time_total = 0
            start_total = time.perf_counter()
            start = time.perf_counter()
        torch.npu.synchronize()
        if self._mst_kv_check_enabled:
            self._mst_capture_warmup_kv()
        warmup_topk_len = 0
        for info in self.warmup_topk:
            warmup_topk_len += info[1]
        self.gsa_warmup_topk.copy_to_cpu(-1)
        if IS_PERFORMANCE_LOG:
            time_warm_up_copy = (time.perf_counter() - start) * 1_000_000
        time_warm_up_dump = self._warmup_dump_blocks()
        self.cal_indexer_k_repr_mean_prefill()
        if IS_PERFORMANCE_LOG:
            time_total = (time.perf_counter() - start_total) * 1_000_000
            self.log.info(
                f"[GSA Time] warmup for rank {self.rank} time_total {time_total}"
                f"time_warm_up_copy {time_warm_up_copy} time_warm_up_dump {time_warm_up_dump}"
            )

    # @time_us
    def execute_finished(self, logits_indices: torch.Tensor, rec_result=None):
        """rec_result 代表当前每个 req 接受了多少个 token。

        契约同 UcmSparseBase.execute_finished：所有路径均返回（可能被修改的）
        logits_indices。
        """
        if not IS_OPEN_GSA or not self.is_decode_node:
            return logits_indices
        if IS_PERFORMANCE_LOG:
            time_prepare = 0
            time_submit = 0
            time_deal_indexer = 0
            start = time.perf_counter()
            start_total = time.perf_counter()
        if len(self.prefetch_topk) == 0 and len(self.warmup_topk) == 0:
            self._refresh_indexer_state(rec_result)
            if IS_PERFORMANCE_LOG and self.rank == 0:
                elapsed = (time.perf_counter() - start) * 1_000_000
                self.log.info(f"[GSA] no prefetch time {elapsed}")
            return logits_indices
        if self.is_prefetch_token:
            time_prepare, time_submit = self._submit_prefetch_with_timing(rec_result)
        if IS_PERFORMANCE_LOG:
            start = time.perf_counter()
        self._refresh_indexer_state(rec_result)
        if IS_PERFORMANCE_LOG and self.rank == 0:
            elapsed = (time.perf_counter() - start) * 1_000_000
        if IS_PERFORMANCE_LOG:
            time_deal_indexer = (time.perf_counter() - start) * 1_000_000
            time_total = (time.perf_counter() - start_total) * 1_000_000
            self.log.info(
                f"[GSA Time] execute_finished for rank {self.rank} "
                f"time_total {time_total} time_prepare {time_prepare} "
                f"time_submit {time_submit} time_deal_indexer {time_deal_indexer}"
            )
        return logits_indices

    def _refresh_indexer_state(self, rec_result):
        """重算本步 indexer 表示、topk 块与 slot 记账（两站点共用）。"""
        self.cal_indexer_k_repr_mean_decode(rec_result)
        self.cal_indexer_topk_blocks(rec_result)
        self.set_indexer_topk_blocks_prefill()
        self.set_indexer_topk_blocks_decode()
        self.update_slot_num()

    def _submit_prefetch_with_timing(self, rec_result):
        """预取提交路径（带计时），返回 prepare/submit 微秒数。"""
        if IS_PERFORMANCE_LOG:
            start = time.perf_counter()
        topk_len_list, req_id_list, is_index_offload, req_seq_len = (
            self._prepare_prefetch_requests(rec_result)
        )
        time_prepare = 0
        if IS_PERFORMANCE_LOG:
            time_prepare = (time.perf_counter() - start) * 1_000_000
            start = time.perf_counter()
        self._submit_prefetch_task(
            topk_len_list, req_id_list, is_index_offload, req_seq_len
        )
        time_submit = 0
        if IS_PERFORMANCE_LOG:
            time_submit = (time.perf_counter() - start) * 1_000_000
        return time_prepare, time_submit

    def _prepare_prefetch_requests(self, rec_result):
        """拷回预取结果，并准备每个请求的序列长度/索引/offload 标记"""
        self.gsa_prefetch_topk.copy_to_cpu(-1)
        topk_len_list = [self.topk_indices_len] * len(self.prefetch_topk)
        req_id_list = [req_prefetch_topk[1] for req_prefetch_topk in self.prefetch_topk]
        is_index_offload = [False] * len(self.prefetch_topk)
        req_seq_len = [None] * len(self.prefetch_topk)
        index_list = []
        for index, req_id in enumerate(req_id_list):
            req_meta = self.gsa_metadata.gsa_stats[req_id]
            req_meta.validate_fixed_q(self.num_spec_tokens)
            index_in_batch = req_meta.index_in_batch
            req_meta.prefetch_topk_step = self.prefetch_engine.step_time
            if self.num_spec_tokens != 1 and rec_result is not None:
                # rec_result 哨兵 -1：req_seq_len 公式对 -1 退化为"本步提交 0
                # token"，语义正确保留原值；张量列索引必须钳 0（负列下标会被
                # torch 静默回绕取错 topk）。
                rec = rec_result[index_in_batch]
                req_seq_len[index] = (
                    req_meta.get_seq_len() - self.num_spec_tokens + rec + 1
                )
                topk_col = index * self.num_spec_tokens + max(rec, 0)
                index_list.append(topk_col)
                self.select_gsa_prefetch_topk[:, index].copy_(
                    self.gsa_prefetch_topk.cpu[:, topk_col]
                )
            else:
                req_seq_len[index] = req_meta.get_seq_len()
                index_list.append(index)
            if IS_INDEXER_OFFLOAD:
                is_index_offload[index] = req_meta.is_indexer_init
        return topk_len_list, req_id_list, is_index_offload, req_seq_len

    def _submit_prefetch_task(
        self, topk_len_list, req_id_list, is_index_offload, req_seq_len
    ):
        if sum(topk_len_list) == 0:
            return
        self.prefetch_space_token = 0
        if self.num_spec_tokens != 1:
            self.prefetch_engine.prefetch_engine_c.submit_prefetch_task(
                topk_len_list,
                list(range(len(topk_len_list))),
                req_id_list,
                self.select_gsa_prefetch_topk,
                is_index_offload,
                req_seq_len,
                self.prefetch_engine.step_time,
            )
        else:
            self.prefetch_engine.prefetch_engine_c.submit_prefetch_task(
                topk_len_list,
                list(range(len(topk_len_list))),
                req_id_list,
                self.gsa_prefetch_topk.cpu,
                is_index_offload,
                req_seq_len,
                self.prefetch_engine.step_time,
            )

    def build_sparse_meta(
        self,
        scheduler_output: SchedulerOutput,
        requests,
        input_batch,
        attn_metadata,
        actual_computed_tokens_by_req=None,
    ) -> None:
        if not IS_OPEN_GSA or not self.is_decode_node:
            return
        if IS_PERFORMANCE_LOG:
            if self.step_cost != 0:
                self.log.info(
                    f"[GSA Time] one step time: "
                    f"{(time.perf_counter() - self.step_cost) * 1_000_000}\n"
                )
            self.step_cost = time.perf_counter()

        if actual_computed_tokens_by_req is not None:
            cached_reqs = scheduler_output.scheduled_cached_reqs
            for req_id in cached_reqs.resumed_req_ids:
                if req_id not in self.preempt_req_output_tokens:
                    continue
                old_offset = self.preempt_req_output_tokens[req_id]
                resume_offset = len(requests[req_id].output_token_ids)
                self.preempt_req_output_tokens[req_id] = resume_offset
                if self.rank == 0:
                    self.log.info(
                        f"[GSA_RESUME_OFFSET] req={req_id} "
                        f"old={old_offset} resume={resume_offset}"
                    )
        self.gsa_metadata = self.build_gsa_metadata(
            scheduler_output, requests, input_batch
        )

        if actual_computed_tokens_by_req is not None:
            for req_id in scheduler_output.num_scheduled_tokens:
                req_meta = self.gsa_metadata.gsa_stats[req_id]
                actual_computed = int(actual_computed_tokens_by_req[req_id])
                assert actual_computed >= 0
                req_meta.num_computed_tokens = actual_computed
                if actual_computed >= req_meta.num_prompt_tokens:
                    req_meta.num_output_tokens = (
                        actual_computed - req_meta.num_prompt_tokens + 1
                    )
        req_ids = list(getattr(input_batch, "req_ids", []))
        self._rebuild_batch_indexes(req_ids)
        self._ensure_store_injected()
        for req_id in scheduler_output.scheduled_cached_reqs.resumed_req_ids:
            self._load_kv_dram(req_id)
        for new_req in scheduler_output.scheduled_new_reqs:
            self._load_kv_dram(new_req.req_id)
        if not self.is_pd_mix:
            self._check_and_wait()
        self.is_all_gsa = len(self.gsa_index) == len(req_ids)
        if len(self.decode_index) == len(req_ids):
            self.has_prefill = False
        else:
            self.has_prefill = True

    def _rebuild_batch_indexes(self, req_ids: list):
        """重建本步各类批索引：decode/gsa 成员、预取触发 req 与 indexer offload req。"""
        stats = self.gsa_metadata.gsa_stats
        self.decode_index = [
            stats[rid].index_in_batch
            for rid in req_ids
            if stats[rid].stage() == SequenceStage.DECODE
        ]
        self.gsa_index = [
            stats[rid].index_in_batch for rid in req_ids if stats[rid].is_gsa()
        ]
        prefetch_trigger_output = 1 if self.is_pd_mix else 0
        num_output_one = [
            rid
            for rid in req_ids
            if self.get_num_output_tokens(rid) == prefetch_trigger_output
        ]
        self.need_prefetch_index = [
            stats[rid].index_in_batch
            for rid in num_output_one
            if stats[rid].num_prompt_tokens > SEG_PREFILL_THRESHOLD
        ]

    def request_begin(self, request_id: ReqType, prompt_token_ids: List[int]):
        pass

    def request_finished_in_scheduler(self, request_id: ReqType):
        if not IS_OPEN_GSA or not self.is_decode_node:
            return
        if request_id in self.preempt_req_output_tokens:
            del self.preempt_req_output_tokens[request_id]
        self.free_indexer_slots(request_id)
        self.gsa_stats.pop(request_id, None)

    def request_finished_in_worker(self, request_id: ReqType):
        self._mst_kv_snapshots.pop(request_id, None)
        if not IS_OPEN_GSA or not self.is_decode_node:
            return
        while self.prefetch_engine.prefetch_engine_c.get_prefetch_status():
            self.prefetch_engine.prefetch_engine_c.wait_prefetch_idle(1000)
        if IS_INDEXER_OFFLOAD:
            while self.prefetch_engine.prefetch_engine_c.get_indexer_status():
                self.prefetch_engine.prefetch_engine_c.wait_indexer_idle(1000)
        if request_id in self.gsa_stats:
            stats = self.gsa_stats.pop(request_id)
            if self.rank == 0:
                if IS_INDEXER_OFFLOAD and stats.slab_host_slot:
                    self.gsa_cpu_shared_pool.free(stats.slab_host_slot)
                if stats.indexer_slab_host_slot:
                    self.indexer_cpu_shared_pool.free(stats.indexer_slab_host_slot)
            self.gsa_preempt_shared_pool.free(stats.req_dump_blocks)
            self.update_slot_num()
        self.preempt_req_output_tokens.pop(request_id, None)
        self.prefetch_engine.del_finish_meta(request_id)
        self._block_hash_injected_reqs.discard(request_id)

    def update_state_after_alloc(self, request: Request, num_blocks: int):
        pass

    def sync_scheduler_stats(self, scheduler_output, requests):
        if not IS_OPEN_GSA or not self.is_decode_node:
            return
        num_sched = scheduler_output.num_scheduled_tokens or {}
        for rid in scheduler_output.preempted_req_ids:
            self.free_indexer_slots(rid)
            self.gsa_stats.pop(rid, None)
        for rid in scheduler_output.finished_req_ids:
            self.free_indexer_slots(rid)
            self.gsa_stats.pop(rid, None)
        for rid in scheduler_output.scheduled_cached_reqs.resumed_req_ids:
            self.free_indexer_slots(rid)
            self.gsa_stats.pop(rid, None)
        for idx, rid in enumerate(num_sched.keys()):
            req = requests.get(rid) if isinstance(requests, dict) else requests[rid]
            st = self.gsa_stats.get(rid)
            if st is None:
                st = GSAReqStat(
                    rid, self._vllm_config, self.topk_layer_num, sched_only=True
                )
                self.gsa_stats[rid] = st
            st.num_prompt_tokens = len(req.prompt_token_ids)
            st.original_prompt_tokens = st.num_prompt_tokens
            st.num_computed_tokens = req.num_computed_tokens
            st.num_scheduled_tokens = num_sched[rid]
            st.num_output_tokens = len(req.output_token_ids)
            st.index_in_batch = idx
            st.original_prompt_block_len = (st.num_prompt_tokens - 1) // self.block_size
            if (
                st.num_prompt_tokens > SEG_PREFILL_THRESHOLD
                and st.num_computed_tokens >= st.num_prompt_tokens
                and st.num_output_tokens >= 1
            ):
                st.is_gsa_init = True
            st.validate_fixed_q(self.num_spec_tokens)

    def allocate_indexer_slots(self, scheduler_output, requests):
        if not IS_OPEN_GSA or not self.is_decode_node or not IS_SCHED_INDEXER_SLOTS:
            return None
        out = {}
        for rid, st in self.gsa_stats.items():
            seq_len = st.num_computed_tokens + st.num_scheduled_tokens
            want = math.ceil(seq_len / self.block_size)
            have = len(self._sched_indexer_slots.get(rid, []))
            if want <= have:
                continue
            need = want - have
            if self.indexer_cpu_shared_pool.get_free_num() < need:
                continue
            new_slots = self.indexer_cpu_shared_pool.allocate(need)
            self._sched_indexer_slots.setdefault(rid, []).extend(new_slots)
            out[rid] = list(new_slots)
        return out

    def free_indexer_slots(self, req_id):
        sched_slots = getattr(self, "_sched_indexer_slots", None)
        if sched_slots is None:
            return
        slots = sched_slots.pop(req_id, None)
        if slots:
            self.indexer_cpu_shared_pool.free(slots)

    def get_is_prefetch_token(self, scheduler_output):
        if not IS_OPEN_GSA or not self.is_decode_node or not IS_SCHED_PREFETCH_STATUS:
            return None
        sm = self._ensure_prefetch_status_sm()
        if sm is None:
            return None
        try:
            return bool(sm.all_ranks_done())
        except Exception:
            return None

    def collect_block_hashes(self, scheduler_output, requests, connector):
        if not IS_OPEN_GSA or not self.is_decode_node or not IS_REUSE_BLOCK_HASHES:
            return {}
        if connector is None:
            return {}
        meta_map = getattr(connector, "requests_meta", None) or {}
        new_ids = [r.req_id for r in scheduler_output.scheduled_new_reqs]
        resumed_ids = list(scheduler_output.scheduled_cached_reqs.resumed_req_ids)
        out = {}
        for rid in new_ids + resumed_ids:
            rm = meta_map.get(rid)
            ids = getattr(rm, "ucm_block_ids", None) if rm is not None else None
            if ids:
                out[rid] = list(ids)
        return out

    def build_gsa_collect_meta(self, scheduler_output, requests, is_prefetch_token):
        if not IS_OPEN_GSA or not self.is_decode_node or not IS_SCHED_COLLECT:
            return None
        num_sched = scheduler_output.num_scheduled_tokens or {}
        order = list(num_sched.keys())
        query_locals = [0]
        for rid in order:
            query_locals.append(query_locals[-1] + num_sched[rid])
        swap_pairs, swap_tokens, prefetch_topk, warmup_topk, use_req_ids, seq_lens = (
            [], [], [], [], [], []
        )
        req_cnt = 0
        for idx, rid in enumerate(order):
            req = requests.get(rid) if isinstance(requests, dict) else requests[rid]
            st = self.gsa_stats.get(rid)
            if st is None:
                continue
            prompt = st.num_prompt_tokens
            if prompt <= SEG_PREFILL_THRESHOLD:
                continue
            stage_prefill = st.num_computed_tokens < prompt
            if self.is_pd_mix:
                is_last_chunk = (
                    st.num_computed_tokens + st.num_scheduled_tokens == prompt
                )
            else:
                is_last_chunk = st.num_output_tokens == 0
            if not is_last_chunk and stage_prefill:
                continue
            if is_last_chunk:
                need = min(st.num_scheduled_tokens, WARMUP_TOPK_LEN)
                warmup_topk.append([
                    list(range(query_locals[idx + 1] - need, query_locals[idx + 1])),
                    need,
                    rid,
                ])
            if st.is_gsa_init and not stage_prefill:
                st.validate_fixed_q(self.num_spec_tokens)
                prefetch_topk.append(
                    [list(range(query_locals[idx], query_locals[idx + 1])), rid]
                )
                swap_pairs.append(
                    [len(swap_tokens), len(swap_tokens) + self.num_spec_tokens]
                )
                use_req_ids.append(rid)
                seq_lens.append(st.num_output_tokens + GSA_SPARSE_LEN)
                req_cnt += 1
                for i in range(query_locals[idx], query_locals[idx + 1]):
                    swap_tokens.append(i)
        prefetch_len = sum(len(p[0]) for p in prefetch_topk)
        warmup_len = sum(w[1] for w in warmup_topk)
        return {
            "order": order,
            "query_locals": query_locals,
            "swap_pairs": swap_pairs,
            "swap_tokens": swap_tokens,
            "prefetch_topk": prefetch_topk,
            "warmup_topk": warmup_topk,
            "use_req_ids": use_req_ids,
            "seq_lens": seq_lens,
            "req_cnt": req_cnt,
            "gsa_prefetch_len": prefetch_len,
            "gsa_warmup_len": warmup_len,
        }

    def update_scheduler_free_slot(self, num):
        if num == 0:
            self.alloc_block_sch = 0
        else:
            self.alloc_block_sch += num

    def estimate_free_slots_sparse(
        self, request: Request, num_blocks_to_allocate, num_new_computed_tokens=0
    ):
        if not self.is_decode_node:
            return False
        num_blocks_to_allocate_total = (
            num_blocks_to_allocate + num_new_computed_tokens // self.block_size
        )
        free_i_num, free_k_num = self.slots_num_manager.read_num()
        free_i_num -= self.alloc_block_sch
        free_k_num -= self.alloc_block_sch
        gsa_preempted_flag = False
        if (
            IS_INDEXER_OFFLOAD
            and len(request.prompt_token_ids) > SEG_PREFILL_THRESHOLD
            and (free_k_num - num_blocks_to_allocate_total) < 20
        ):
            gsa_preempted_flag = True
        if free_i_num - num_blocks_to_allocate_total < 20:
            gsa_preempted_flag = True
        if gsa_preempted_flag:
            pass
        else:
            self.alloc_block_sch += num_blocks_to_allocate_total
        return gsa_preempted_flag

    def estimate_num_slots_sparsed(self, request: Request, num_spec_slots=3) -> int:
        if not IS_OPEN_GSA or not self.is_decode_node:
            return INVALID_SLOT
        if request.status == RequestStatus.PREEMPTED:
            self.preempt_req_output_tokens[request.request_id] = (
                request.num_output_tokens
            )

        if request.request_id in self.preempt_req_output_tokens:
            num_output_tokens = (
                request.num_output_tokens
                - self.preempt_req_output_tokens[request.request_id]
            )
        else:
            num_output_tokens = request.num_output_tokens

        if num_output_tokens == 0 or request.num_prompt_tokens <= SEG_PREFILL_THRESHOLD:
            return INVALID_SLOT
        output_len = num_output_tokens
        num_tokens_sparsed = output_len + GSA_SPARSE_LEN + num_spec_slots
        return num_tokens_sparsed

    def allocate_slots(self, kv_cache_manager, request, num_slots_sparsed):
        if not IS_OPEN_GSA or not self.is_decode_node:
            return None
        coordinator = kv_cache_manager.coordinator
        block_pool = kv_cache_manager.block_pool
        kv_cache_groups = kv_cache_manager.kv_cache_config.kv_cache_groups

        num_output_tokens = self._resolve_output_tokens(request)

        first_sparse = not getattr(request, "gsa_sparse_initialized", False)
        if first_sparse:
            assert num_output_tokens >= 1
            assert request.num_output_placeholders == 0
            kv_cache_manager.free(request)
            request.block_hashes = []
            request.cache_salt = "gsa" + uuid.uuid4().hex
            request.gsa_sparse_initialized = True

        num_blocks_to_allocate = self._get_num_blocks_to_allocate(
            coordinator, request, num_slots_sparsed, kv_cache_groups
        )
        if num_blocks_to_allocate is None:
            return None
        manual_preempt = False
        gsa_preempted_flag = False
        if num_output_tokens > 1:
            gsa_preempted_flag = self.estimate_free_slots_sparse(
                request, num_blocks_to_allocate
            )
        if (
            manual_preempt
            or num_blocks_to_allocate > block_pool.get_num_free_blocks()
            or gsa_preempted_flag
        ):
            return None
        if "num_tokens_main_model" in inspect.signature(
            coordinator.allocate_new_blocks
        ).parameters:
            coordinator.allocate_new_blocks(
                request.request_id,
                num_slots_sparsed,
                num_slots_sparsed,
            )
        else:
            coordinator.allocate_new_blocks(request.request_id, num_slots_sparsed, 0)
        blocks = coordinator.single_type_managers[0].req_to_blocks[request.request_id]
        return KVCacheBlocks(tuple([blocks]))

    def _resolve_output_tokens(self, request) -> int:
        """抢占请求按原始记账还原真实 output_len。"""
        if request.request_id in self.preempt_req_output_tokens:
            # handle preempt: get the TRUE output_len
            return (
                request.num_output_tokens
                - self.preempt_req_output_tokens[request.request_id]
            )
        return request.num_output_tokens

    def _get_num_blocks_to_allocate(
        self, coordinator, request, num_slots_sparsed, kv_cache_groups
    ):
        """按 vllm-ascend 版本分派块数计算；版本不识别返回 None。"""
        new_computed_block_list = tuple([] for _ in range(len(kv_cache_groups)))
        params = inspect.signature(
            coordinator.get_num_blocks_to_allocate
        ).parameters
        if "num_local_computed_tokens" in params:
            return coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=num_slots_sparsed,
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=0,
                total_computed_tokens=0,
                num_local_computed_tokens=0,
                num_tokens_main_model=num_slots_sparsed,
            )

        if "num_tokens_main_model" in params:
            return coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=num_slots_sparsed,
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=0,
                total_computed_tokens=0,
                num_tokens_main_model=num_slots_sparsed,
            )

        if "num_encoder_tokens" in params:
            return coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=num_slots_sparsed,
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=0,
            )
        return None

    def _get_rank_load_hash(self, req_id):
        req_meta = self.gsa_metadata.gsa_stats[req_id]
        block_hashes = req_meta.block_hashes
        num_per_rank = math.ceil(len(block_hashes) / self.tp_size)
        start = num_per_rank * self.rank
        end = min(num_per_rank * (self.rank + 1), len(block_hashes))
        return block_hashes[start:end]

    def _check_and_wait(self):
        for req_id, task_id in list(self.ucm_task_id.items()):
            status = self.ucm_prefetch_engine.ucm_check(task_id)
            if status < 0:
                self.log.error(
                    f"[GSA] ERROR ucm_check for req_id {req_id}, "
                    f"task {task_id}: {status}\n"
                )
                del self.ucm_task_id[req_id]
                continue
            if status != 1:
                continue
            ret = self.ucm_prefetch_engine.ucm_wait(task_id)
            if ret != 0:
                self.log.error(
                    f"[GSA] ERROR ucm_wait for req_id {req_id}, "
                    f"task {task_id}: {ret}\n"
                )
            del self.ucm_task_id[req_id]

    def _load_kv_dram(self, req_id):
        # PD 分离模式下，decode 节点在请求到达时按 rank 分片做 UCM lookup，
        # 命中部分提交 DRAM 加载任务；PD 混合模式无需此路径。
        if not IS_OPEN_GSA or self.is_pd_mix:
            return
        if not self.is_decode_node:
            return
        req_meta = self.gsa_metadata.gsa_stats[req_id]
        if req_meta.num_prompt_tokens <= SEG_PREFILL_THRESHOLD:
            return
        block_hashes = self._get_rank_load_hash(req_id)
        ids = np.ascontiguousarray(
            np.frombuffer(b"".join(block_hashes), dtype=np.uint8)
        )
        lookup_ids = ids
        retry = 0
        start = time.perf_counter()
        while True:
            result = self.ucm_prefetch_engine.ucm_lookup(lookup_ids)
            if all(result):
                break
            miss_pos = [i for i, hit in enumerate(result) if not hit]
            retry += 1
            if retry > UCM_LOOKUP_MAX_RETRY:
                self.log.error(f"[GSA] ERROR look up timeout for req_id {req_id}\n")
                return
            lookup_ids = np.ascontiguousarray(
                lookup_ids.reshape(-1, 16)[miss_pos].reshape(-1)
            )
            time.sleep(UCM_LOOKUP_TIME_SPACE)
        if IS_PERFORMANCE_LOG:
            self.log.info(
                f"[GSA] ucm lookup time for req_id {req_id}: "
                f"{(time.perf_counter() - start) * 1_000_000}\n"
            )
            start = time.perf_counter()
        task_id = self.ucm_prefetch_engine.ucm_load_ssd(ids)
        if task_id <= 0:
            self.log.error(
                f"[GSA] ERROR ucm_load_ssd rejected for req_id {req_id}: {task_id}\n"
            )
            return
        self.ucm_task_id[req_id] = task_id
        if IS_PERFORMANCE_LOG:
            self.log.info(
                f"[GSA] submit load task for req_id {req_id}: "
                f"{(time.perf_counter() - start) * 1_000_000}\n"
            )

    def _init_slab_preempt_kv(self):
        k_shape = (
            self.max_model_len // self.block_size * 2,
            self.layer_num,
            self.block_size,
            self.num_head,
            self.k_dim,
        )
        self._slab_preempt_k = torch.empty(
            k_shape,
            dtype=self.dtype,
            device=torch.device("cpu"),
            pin_memory=True,
        )
        self._slab_preempt_k_ptr = int(self._slab_preempt_k.data_ptr())
        self._slab_preempt_k_offset = (
            self.layer_num
            * self.block_size
            * self.num_head
            * self.k_dim
            * self._slab_preempt_k.element_size()
        )
        if not self.enable_sparse_sfa_c8:
            v_shape = (
                self.max_model_len // self.block_size * 2,
                self.layer_num,
                self.block_size,
                self.num_head,
                self._vllm_config.model_config.hf_text_config.qk_rope_head_dim,
            )
            self._slab_preempt_v = torch.empty(
                v_shape,
                dtype=self.dtype,
                device=torch.device("cpu"),
                pin_memory=True,
            )
            self._slab_preempt_v_ptr = int(self._slab_preempt_v.data_ptr())
            self._slab_preempt_v_offset = (
                self.layer_num
                * self.block_size
                * self.num_head
                * self._vllm_config.model_config.hf_text_config.qk_rope_head_dim
                * self._slab_preempt_v.element_size()
            )
        else:
            self._slab_preempt_v = self._slab_preempt_k
            self._slab_preempt_v_ptr = self._slab_preempt_k_ptr
            self._slab_preempt_v_offset = self._slab_preempt_k_offset

    def _init_indexer_preempt(self):
        if IS_INDEXER_OFFLOAD:
            indexer_k_shape = (
                self.max_model_len // self.block_size * 2,
                self.layer_num,
                self.block_size,
                1,
                128,
            )
            # dtype 跟随 indexer(li) c8 cache（_copy_preempt_kv_blocks 直接
            # copy_，要求与 indexer_k_cache_sparse 同 dtype）
            self.indexer_cache_preempt = torch.empty(
                indexer_k_shape,
                dtype=self.li_c8_k_dtype,
                device=torch.device("cpu"),
                pin_memory=True,
            )
            self.indexer_cache_preempt_i_ptr = int(
                self.indexer_cache_preempt.data_ptr()
            )
            self.indexer_cache_preempt_i_offset = (
                self.layer_num
                * self.block_size
                * 128
                * self.indexer_cache_preempt.element_size()
            )
            indexer_k_repr_shape = (self.layer_num, self.num_blocks, 1, 1, 128)
            self.indexer_k_repr = torch.empty(
                indexer_k_repr_shape,
                dtype=self.li_c8_k_dtype,
                device=self.device,
                pin_memory=False,
            )

    def _init_kv_load_buffers(self):
        self._init_k_load_buffers()
        self._init_v_load_buffers()
        self._init_load_index_buffers()

    def _init_k_load_buffers(self):
        """KV 加载 staging 的 K 腿：共享 host/device buffer + per-layer last chunk。"""
        k_buffer_shape = (
            STREAM_NUM,
            KVCACHE_BUFFER_SIZE * self.block_size * self.num_head * self.max_bs,
            self.k_dim,
        )
        self._buff_host_k = torch.empty(
            k_buffer_shape,
            dtype=self.dtype,
            device=torch.device("cpu"),
            pin_memory=True,
        )
        self._buff_device_k = torch.empty(
            k_buffer_shape, dtype=self.dtype, device=self.device, pin_memory=False
        )
        k_buffer_shape = (
            GSA_SPARSE_LEN // self.block_size,
            self.num_head,
            self.block_size,
            self.k_dim,
        )
        self.last_chunk_k_buffer = [
            torch.empty(
                k_buffer_shape,
                dtype=self.dtype,
                device=torch.device("cpu"),
                pin_memory=True,
            )
            for _ in range(self.layer_num)
        ]

    def _init_v_load_buffers(self):
        """V 腿：mla/耦合布局下与 K 别名复用，否则独立分配。"""
        if self.enable_sparse_sfa_c8:
            self._buff_host_v = self._buff_host_k
            self._buff_device_v = self._buff_device_k
            self.last_chunk_v_buffer = self.last_chunk_k_buffer
            return
        v_dim = self._vllm_config.model_config.hf_text_config.qk_rope_head_dim
        v_buffer_shape = (
            STREAM_NUM,
            KVCACHE_BUFFER_SIZE * self.block_size * self.num_head * self.max_bs,
            v_dim,
        )
        self._buff_host_v = torch.empty(
            v_buffer_shape,
            dtype=self.dtype,
            device=torch.device("cpu"),
            pin_memory=True,
        )
        self._buff_device_v = torch.empty(
            v_buffer_shape, dtype=self.dtype, device=self.device, pin_memory=False
        )
        v_buffer_shape = (
            GSA_SPARSE_LEN // self.block_size,
            self.num_head,
            self.block_size,
            v_dim,
        )
        self.last_chunk_v_buffer = [
            torch.empty(
                v_buffer_shape,
                dtype=self.dtype,
                device=torch.device("cpu"),
                pin_memory=True,
            )
            for _ in range(self.layer_num)
        ]

    def _init_load_index_buffers(self):
        """加载目的索引 buffer（host pin + device 镜像）。"""
        dst_index_shape = (
            STREAM_NUM,
            2048 * self.max_bs,
        )
        self._load_index_host = torch.empty(
            dst_index_shape,
            dtype=torch.int64,
            device=torch.device("cpu"),
            pin_memory=True,
        )
        self._load_index_device = torch.empty(
            dst_index_shape, dtype=torch.int64, device=self.device, pin_memory=False
        )

    def init_host_slabs_from_kv(self, num_slab_blocks):
        if self._buff_host_k is None:
            print(
                " ========================== initialize slab host ========================== "
            )
            self.num_blocks = num_slab_blocks
            self._init_slab_preempt_kv()
            self._init_indexer_preempt()
            self._init_kv_load_buffers()
            print(
                " ========================== initialize slab host success ========================== "
            )

    def init_kvcache_ptrs(self, kv_cache, indexer_cache, indexer_scale, layer_id):
        if self.kv_caches[layer_id] is None:
            self.kv_caches[layer_id] = kv_cache
            self.indexer_k_cache_sparse[layer_id] = indexer_cache
            self.indexer_scale[layer_id] = indexer_scale
            self.prefetch_engine.prefetch_engine_c.set_kvTensor_Layer(
                kv_cache[0],
                kv_cache[1],
                self.last_chunk_k_buffer[layer_id],
                self.last_chunk_v_buffer[layer_id],
                layer_id,
            )
            if IS_INDEXER_OFFLOAD:
                if indexer_cache is not None:
                    self._last_indexer_cache = indexer_cache
                if getattr(self, "_last_indexer_cache", None) is not None:
                    self.prefetch_engine.prefetch_engine_c.set_kvTensor_Index(
                        layer_id,
                        self._last_indexer_cache,
                    )
