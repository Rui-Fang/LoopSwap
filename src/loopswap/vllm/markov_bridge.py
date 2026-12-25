"""Bindings for selectors using the LoopSwap two-state Markov cache."""
from functools import lru_cache
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from .planner_bridge import BatchUnionCoordinator, VISITS, load_batch_union_lib

OEA = ("OEA-Std", "OEA-Cache")
SELECTORS = {name: mode for mode, name in enumerate((*OEA, "XShare-TopK", "XShare-WarmMod"), 3)}
UNIT_WEIGHTS = np.ones(VISITS, dtype=np.float64)


@lru_cache(maxsize=1)
def planner_library():
    source = Path(__file__).parents[1] / "core/cpp/markov_planner.cpp"
    header = Path(__file__).parents[1] / "core/cpp/markov_selectors.h"
    flags = ["-O3", "-ffp-contract=off", "-std=c++17", "-shared", "-fPIC"]
    digest = hashlib.sha256(source.read_bytes() + header.read_bytes() + repr(flags).encode()).hexdigest()[:20]
    root = Path(os.environ.get("LOOPSWAP_GPU_SIM_CACHE") or (Path(tempfile.gettempdir()) / "loopswap_gpu_sim")) / "host"
    root.mkdir(parents=True, exist_ok=True)
    library = root / f"markov_planner_{digest}.so"
    if not library.is_file():
        with tempfile.TemporaryDirectory(dir=root) as directory:
            build = Path(directory) / library.name
            subprocess.run(["c++", *flags, str(source), "-o", str(build)], check=True)
            build.replace(library)
    return load_batch_union_lib(library)


class MarkovCoordinator(BatchUnionCoordinator):
    def __init__(self, config, *, step_weights=UNIT_WEIGHTS, use_exchange=False):
        super().__init__(
            planner_library(), config, step_weights=step_weights, lam=config.lambda_,
            use_exchange=use_exchange,
            eviction_mode={"unified_lru": 1, "unified_lfu": 3}.get(config.eviction, 0),
            selector_mode=SELECTORS.get(config.policy, 0),
        )
        if any(not ptr for ptr in self.ptrs):
            self.close()
            raise RuntimeError("Markov planner rejected cache geometry")

    def plan_decode(self, *args, **kwargs):
        count, changed = super().plan_decode(*args, **kwargs)
        if count < 0:
            raise ValueError("Markov planner rejected the routing packet")
        return count, changed


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("gpu_sim_kernel.cu")
    header = Path(__file__).parents[1] / "core/cpp/markov_selectors.h"
    flags = ["-O3", "--fmad=false", "-lineinfo", "-gencode=arch=compute_90,code=sm_90"]
    abi = repr((torch.__version__, torch.version.cuda, sys.version, flags, "sm90"))
    digest = hashlib.sha256(source.read_bytes() + header.read_bytes() + abi.encode()).hexdigest()[:20]
    directory = Path(os.environ.get("LOOPSWAP_GPU_SIM_CACHE", tempfile.gettempdir())) / f"markov_{digest}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "build.flock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (directory / "lock").unlink(missing_ok=True)
        canonical = directory / source.name
        canonical_header = directory / header.name
        if not canonical.is_file() or not canonical_header.is_file():
            canonical.write_bytes(source.read_bytes())
            canonical_header.write_bytes(header.read_bytes())
        return load(
            name=f"loopswap_markov_{digest}", sources=[str(canonical)], build_directory=str(directory),
            extra_cuda_cflags=flags, extra_cflags=["-O3"], verbose=True,
        )


class MarkovSimulator:
    tracks_history = False

    def __init__(self, config, device):
        self.module = extension()
        self.config = config
        self.selector = SELECTORS[config.policy]
        self.capacity = 24 * config.c
        self.state = torch.empty((config.num_groups, self.module.state_bytes()), dtype=torch.uint8, device=device)
        self.template = torch.empty_like(self.state[:1])
        self.module.init(self.template)
        self.metadata = torch.full((config.num_groups, 16), -1, dtype=torch.int32, device=device)
        self.locations = torch.empty((config.num_groups, 24, 128), dtype=torch.int32, device=device)
        self.counters = torch.empty((config.num_groups, 3), dtype=torch.int64, device=device)
        self.reset_cache()

    @property
    def allocated_bytes(self):
        return sum(tensor.numel() * tensor.element_size() for tensor in
                   (self.state, self.template, self.metadata, self.locations, self.counters))

    @torch.inference_mode()
    def reset_cache(self):
        self.state.copy_(self.template.expand_as(self.state), non_blocking=True)

    @torch.inference_mode()
    def reset_group(self, group):
        self.state[group:group+1].copy_(self.template, non_blocking=True)

    @torch.inference_mode()
    def set_metadata(self, metadata):
        array = np.ascontiguousarray(metadata, dtype=np.int32)
        if array.shape != tuple(self.metadata.shape):
            raise ValueError("Expected (groups,16) scheduler metadata")
        self.metadata.copy_(torch.from_numpy(array), non_blocking=True)

    def set_layout(self, layout):
        metadata = np.full((self.config.num_groups, 16), -1, np.int32)
        metadata[:, :4] = layout.members
        for group, rows in enumerate(layout.prefill_groups):
            metadata[group, 4:4+len(rows)] = rows
        self.set_metadata(metadata)

    def visit(self, visit, packet, selected, offsets=(0, 0, 0, 0), *, bias=None):
        self.module.run(self.state, self.metadata, packet, selected, visit, self.capacity,
                        self.config.lambda_, 1.0, 0, self.selector, offsets[3])

    def inspect(self):
        self.module.inspect(self.state, self.locations, self.counters)
        return self.locations.cpu().numpy(), self.counters.cpu().numpy()

    def group_misses(self, group):
        span = slice(group, group+1)
        self.module.inspect(self.state[span], self.locations[span], self.counters[span])
        misses, prefill, _ = self.counters[group].tolist()
        return misses - prefill
