"""Fixed-address, asynchronous CUDA simulator for resident_sim only.

History records 16-bit activation timestamps, and renewal sums
traverse events in their original order. No host planner is used by ``visit``.
"""
from functools import lru_cache
import fcntl
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from .routing_policies import FACILITY

POLICIES = {
    'Renewal': 0, 'Facility-Location': 1, 'Facility-Location-NoChi': 1,
    'Facility-Location-TwoSided': 1, 'Uniform Cache-Bias': 2, 'MoCCE': 3,
    'CECAR-style': 4, 'Drop-Miss': 5, 'AdapMoE': 6, 'SwapMoE': 7, 'MoE-CORE': 8,
}


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name('renewal_gpu_sim_kernel.cu')
    header = source.with_name('gpu_sim_math.cuh')
    flags = ['-O3', '--fmad=false', '-lineinfo', '-gencode=arch=compute_90,code=sm_90']
    abi = repr((torch.__version__, torch.version.cuda, sys.version, flags, 'sm90'))
    digest = hashlib.sha256(source.read_bytes() + header.read_bytes() + abi.encode()).hexdigest()[:20]
    root = Path(os.environ.get('LOOPSWAP_GPU_SIM_CACHE') or (Path(tempfile.gettempdir()) / 'loopswap_gpu_sim'))
    directory = root / digest
    directory.mkdir(parents=True, exist_ok=True)
    # flock releases on process death; PyTorch's own build lock remains inside it.
    # Each immutable source/ABI digest owns a separate extension directory.
    with (directory / 'build.flock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stale = directory / 'lock'
        if stale.exists():
            stale.unlink()
        canonical = directory / 'gpu_sim_kernel.cu'
        if not canonical.exists():
            canonical.write_bytes(source.read_bytes())
            (directory / header.name).write_bytes(header.read_bytes())
        os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0')
        return load(name='loopswap_gpu_sim_' + digest, sources=[str(canonical)],
                    build_directory=str(directory), extra_cuda_cflags=flags,
                    extra_cflags=['-O3'], verbose=True)


HISTORY_CHUNK_BYTES = 128
HISTORY_CHUNK_EVENTS = 62


def history_chunks(max_tokens):
    """Worst-case timestamp chunks, including one partial tail per expert."""
    if not 1 <= max_tokens <= 65536:
        raise ValueError('History requires 1 to 65536 tokens')
    return (8 * max_tokens + 128 * (HISTORY_CHUNK_EVENTS - 1)) // HISTORY_CHUNK_EVENTS


class GPUSimulator:
    def __init__(self, config, coordinator, device, *, max_tokens=16385):
        if config.mode != 'resident_sim' or config.policy not in POLICIES:
            raise ValueError('GPU simulator requires a supported resident_sim policy')
        if config.num_groups > 24:
            raise ValueError('GPU simulator supports at most 24 logical groups')
        if config.eviction not in ('auto', 'unified_lru', 'renewal', 'schedule_lru'):
            raise ValueError('GPU simulator does not implement this eviction override')
        self.config, self.device = config, torch.device(device)
        self.module = extension()
        self.policy = POLICIES[config.policy]
        chunks = history_chunks(max_tokens)
        self.max_tokens = max_tokens
        self.tracks_history = self.policy < 7 and (
            self.policy == 4 or config.eviction_id not in (1, 3))
        self.chi = np.ones(48, np.float64)
        self.spread = np.zeros(24, np.float64)
        if config.policy in FACILITY or config.separable_chi:
            self.chi[:] = coordinator.effective_chi
        elif config.policy == 'AdapMoE':
            self.chi[:] = np.maximum(coordinator.chi, 1.)
        if config.policy == 'MoCCE':
            self.spread[:] = coordinator.mocce
        fit = coordinator.fit
        if fit is None:
            fit = (np.full((48, 128), 8/128, np.float64),
                   np.ones((48, 3, 128), np.float64), np.ones((48, 513), np.float64))
        self.prior, self.transition, self.ages = (
            torch.tensor(array, dtype=torch.float64, device=self.device) for array in fit)
        initial = np.zeros((24, 128), np.float64)
        quotas = np.full(24, config.c, np.int32)
        if self.policy == 8:
            from .additional_policies import layer_quotas, normalized
            quotas, importance = layer_quotas(fit[0], config.slot_counts)
            initial = normalized(importance)
        self.initial_scores = torch.tensor(initial, dtype=torch.float64, device=self.device)
        self.quotas = torch.tensor(quotas, dtype=torch.int32, device=self.device)
        # Python and the CPU planner use the same correctly rounded binary64 division.
        self.harmonic = torch.tensor([0.] + [1./i for i in range(1, max_tokens+1)],
                                     dtype=torch.float64, device=self.device)
        self.state = torch.empty((config.num_groups, self.module.state_bytes()),
                                 dtype=torch.uint8, device=self.device)
        self.template = torch.empty_like(self.state[:1])
        self.module.init(self.template, self.prior, self.initial_scores)
        history_shape = ((config.num_groups, 4, 48, chunks, HISTORY_CHUNK_BYTES)
                         if self.tracks_history else (0, 0, 0, 0, 0))
        self.history = torch.empty(history_shape, dtype=torch.uint8, device=self.device)
        self.metadata = torch.full((config.num_groups, 16), -1, dtype=torch.int32, device=self.device)
        self.empty_bias = torch.empty(0, dtype=torch.float32, device=self.device)
        self.locations = torch.empty((config.num_groups, 24, 128), dtype=torch.int32, device=self.device)
        self.counters = torch.empty((config.num_groups, 3), dtype=torch.int64, device=self.device)
        self.reset_cache()

    @property
    def allocated_bytes(self):
        return sum(value.numel()*value.element_size() for value in vars(self).values()
                   if isinstance(value, torch.Tensor) and value.is_cuda)

    @torch.inference_mode()
    def reset_cache(self):
        self.state.copy_(self.template.expand_as(self.state), non_blocking=True)

    @torch.inference_mode()
    def reset_group(self, group):
        if not 0 <= group < self.config.num_groups:
            raise IndexError(group)
        self.state[group:group+1].copy_(self.template, non_blocking=True)

    @torch.inference_mode()
    def set_metadata(self, metadata):
        """Upload scheduler-owned CPU metadata once per model step, never read GPU data."""
        array = np.asarray(metadata, dtype=np.int32)
        if array.shape != (self.config.num_groups, 16):
            raise ValueError('Expected (groups,16) scheduler metadata')
        # Pageable source avoids CachingHostAllocator allocations on every step.
        # CUDA stages this small contiguous H2D payload before returning; the
        # destination retains its fixed address for graph replay.
        host = torch.from_numpy(np.ascontiguousarray(array))
        self.metadata.copy_(host, non_blocking=True)

    def set_layout(self, layout):
        metadata = np.full((self.config.num_groups, 16), -1, np.int32)
        metadata[:, :4] = layout.members
        starts = {end-1: begin for begin, end in layout.prefill_spans}
        for g, rows in enumerate(layout.prefill_groups):
            metadata[g, 4:4+len(rows)] = rows
            for b, row in enumerate(rows):
                metadata[g, 8+2*b:10+2*b] = starts[int(row)], int(row)+1
        self.set_metadata(metadata)

    def visit(self, j, packet, selected, offsets=(0, 0, 0, 0), *, bias=None):
        from ..core.schedule import VISITS

        self.module.run(self.state, self.history, self.metadata, packet, selected,
                        self.prior, self.transition, self.ages, self.harmonic, self.quotas,
                        self.empty_bias if bias is None else bias, j, self.policy,
                        self.config.strength / (float(self.chi[j]) if self.config.separable_chi and self.config.policy not in FACILITY else 1.), float(self.chi[j]),
                        float(self.spread[VISITS[j][0]]), 24*self.config.c,
                        self.config.refresh_interval, self.config.eviction_id, *offsets)

    def inspect(self):
        """Explicit readback for parity tests and group completion only."""
        self.module.inspect(self.state, self.locations, self.counters)
        return self.locations.cpu().numpy(), self.counters.cpu().numpy()

    def group_misses(self, group):
        self.module.inspect(self.state[group:group+1], self.locations[group:group+1],
                            self.counters[group:group+1])
        counters = self.counters[group].cpu().numpy()
        return int(counters[0]-counters[1])
