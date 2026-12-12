"""Direct-to-Host native Inkling2 runner supporting arbitrary max_num_seqs (1..16) and max_model_len (128..8192)."""
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn


def drop_pages(model):
    weights = model / "model-00001-of-00001.safetensors"
    if weights.exists():
        with weights.open("rb") as f:
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _register_cpu_experts(self, name, shape, dtype, per_expert=True, loader=None):
    if per_expert:
        shape = (self.num_experts, *shape)
    dev = "cpu" if per_expert else None
    param = nn.Parameter(torch.empty(shape, dtype=dtype, device=dev), requires_grad=False)
    if loader is None:
        loader = self._load_expert_shard if per_expert else self._load_full
    from vllm.model_executor.utils import set_weight_attrs
    set_weight_attrs(param, {"weight_loader": loader})
    self.register_parameter(name, param)


class Runner:
    def __init__(self, max_model_len: int = 128, max_num_seqs: int = 16, *, model=None):
        from vllm import EngineArgs
        from vllm.config import set_current_vllm_config
        from vllm.distributed import init_distributed_environment, initialize_model_parallel
        from vllm.model_executor.model_loader import get_model_loader
        from vllm.models.inkling2.nvidia.moe import Inkling2Experts
        torch.cuda.set_device(0)
        torch.set_num_threads(1)
        self.max_model_len = int(max_model_len)
        self.max_num_seqs = int(max_num_seqs)
        # Round up max_model_len to multiple of 16
        assert self.max_model_len % 16 == 0
        model = Path(model or os.environ["LOOPSWAP_MODEL_DIR"]).resolve()
        args = EngineArgs(
            model=str(model),
            max_model_len=max(8192, self.max_model_len),
            max_num_seqs=max(16, self.max_num_seqs),
            max_num_batched_tokens=max(2048, self.max_num_seqs * 256),
            enforce_eager=True,
            limit_mm_per_prompt={"image": 0},
            enable_prefix_caching=False,
        )
        self.cfg = args.create_engine_config()
        self.context = set_current_vllm_config(self.cfg)
        self.context.__enter__()
        with tempfile.NamedTemporaryFile(delete=False) as rendezvous:
            url = "file://" + rendezvous.name
        init_distributed_environment(1, 0, url, 0)
        initialize_model_parallel(1, 1)
        from unittest.mock import patch
        with patch.object(Inkling2Experts, "_register", _register_cpu_experts):
            self.model = get_model_loader(self.cfg.load_config).load_model(
                vllm_config=self.cfg, model_config=self.cfg.model_config
            )
        torch.cuda.synchronize()
        drop_pages(model)
        self.owners = self.cfg.compilation_config.static_forward_context
        self.allocate_kv(self.max_num_seqs, self.max_model_len)

    def allocate_kv(self, max_seqs: int, seq_len: int):
        assert seq_len % 16 == 0
        self.kv_max_seqs = int(max_seqs)
        self.kv_seq_len = int(seq_len)
        for owner in self.owners.values():
            owner.kv_cache = None
        torch.cuda.empty_cache()
        for owner in self.owners.values():
            conv = hasattr(owner, "stream_ranges")
            width = owner.head_size if conv else 2 * owner.head_dim
            block = owner.block_size if conv else 16
            owner.kv_cache = torch.zeros(
                (self.kv_max_seqs * self.kv_seq_len // block, owner.num_kv_heads, block, width),
                device="cuda",
                dtype=torch.bfloat16,
            )

    def kv_bytes(self):
        return sum(int(o.kv_cache.nbytes) for o in self.owners.values() if o.kv_cache is not None)

    def inputs(self, b: int, q: int, start_pos: int = 0):
        assert b <= self.kv_max_seqs
        assert start_pos + q <= self.kv_seq_len
        opts = dict(device="cuda", dtype=torch.int32)
        req = torch.arange(b, **opts).repeat_interleave(q)
        pos = (torch.arange(q, device="cuda") + start_pos).repeat(b)
        slot = req.long() * self.kv_seq_len + pos
        lens = torch.full((b,), start_pos + q, **opts)
        common = dict(
            slot_mapping=slot,
            query_start_loc=torch.arange(b + 1, **opts) * q,
            seq_lens=lens,
            num_actual_tokens=b * q,
            max_query_len=q,
            num_decode_reqs=b if q == 1 else 0,
            num_decode_tokens=b if q == 1 else 0,
            query_lens_cpu=np.full(b, q),
            seq_lens_cpu=np.full(b, start_pos + q),
        )
        def table(block):
            return torch.arange(b * self.kv_seq_len // block, **opts).view(b, -1)
        attention = SimpleNamespace(**common, block_table=table(16))
        conv = SimpleNamespace(block_table=table(4), seq_idx=req, query_start=req * q, slot_mapping=slot)
        md = {name: conv if hasattr(owner, "stream_ranges") else attention for name, owner in self.owners.items()}
        return SimpleNamespace(pos=pos, slot=slot, lens=lens, md=md, ids=torch.zeros_like(pos), q=q)

    def forward(self, data):
        from vllm.forward_context import set_forward_context
        with set_forward_context(data.md, self.cfg, num_tokens=data.ids.numel()):
            hidden = self.model(data.ids, data.pos)
            return self.model.compute_logits(hidden[data.q - 1 :: data.q].contiguous())


class Batch:
    def __init__(self, runner: Runner, b: int, prompt_len: int = 64, prefill_chunk: int = 256):
        self.runner = runner
        self.b = int(b)
        self.prompt_len = int(prompt_len)
        self.prefill_chunk = int(prefill_chunk)
        self.dec = runner.inputs(self.b, 1, start_pos=self.prompt_len)

    def run(self, prompts, steps: int, store, save: bool = False, *, teacher=None):
        if steps < 0:
            raise ValueError(f"steps must be non-negative, got {steps}")
        if self.prompt_len + int(steps) > self.runner.kv_seq_len:
            raise ValueError(
                f"Decode trajectory prompt_len({self.prompt_len}) + steps({steps}) "
                f"exceeds kv_seq_len({self.runner.kv_seq_len})"
            )
        if teacher is not None:
            teacher = torch.as_tensor(teacher, dtype=torch.long, device="cuda")
            if teacher.shape != (self.b, steps + 1):
                raise ValueError("Teacher forcing requires one input plus one target per step")
            loss = torch.zeros((), dtype=torch.float64, device="cuda")
        store.reset()
        store.is_decode = False
        store.measure_spans = False
        # Chunk prefill to bound activation memory.
        pt = torch.tensor(prompts, dtype=torch.long)
        assert pt.shape == (self.b, self.prompt_len), (pt.shape, (self.b, self.prompt_len))
        first = None
        for pos0 in range(0, self.prompt_len, self.prefill_chunk):
            q = min(self.prefill_chunk, self.prompt_len - pos0)
            inp = self.runner.inputs(self.b, q, start_pos=pos0)
            inp.ids.copy_(pt[:, pos0 : pos0 + q].reshape(-1))
            first = self.runner.forward(inp)

        self.dec.ids.copy_(first.argmax(-1))
        self.dec.pos.fill_(self.prompt_len)
        self.dec.slot.copy_(torch.arange(self.b, device="cuda") * self.runner.kv_seq_len + self.prompt_len)
        self.dec.lens.fill_(self.prompt_len + 1)
        torch.cuda.synchronize()

        store.counters()
        store.is_decode = True
        store.measure_spans = True
        traces = [first.cpu()] if save else []
        t0 = time.perf_counter()
        for i in range(steps):
            if teacher is not None:
                self.dec.ids.copy_(teacher[:, i])
            logits = self.runner.forward(self.dec)
            if teacher is None:
                self.dec.ids.copy_(logits.argmax(-1))
            else:
                loss.add_(torch.nn.functional.cross_entropy(logits.float(), teacher[:, i + 1], reduction="sum"))
            self.dec.pos.add_(1)
            self.dec.slot.add_(1)
            self.dec.lens.add_(1)
            if save:
                traces.append(logits.cpu())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        store.is_decode = False
        self.nll = None if teacher is None else loss.item()
        return traces, elapsed
