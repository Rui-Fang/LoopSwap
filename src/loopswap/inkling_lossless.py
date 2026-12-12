"""Host bindings for the physical expert cache."""

import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def library():
    source = Path(__file__).parent / "core/cpp/inkling_cache.cpp"
    key = hashlib.sha256(
        source.read_bytes() + source.with_name("inkling_renewal.h").read_bytes()
    ).hexdigest()[:16]
    directory = (
        Path(os.environ.get("LOOPSWAP_BUILD_CACHE", tempfile.gettempdir())) / f"loopswap-{os.getuid()}"
    )
    directory.mkdir(mode=0o700, exist_ok=True)
    target = directory / f"cache-{key}.so"
    if not target.exists():
        tmp = target.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            ["c++", "-O3", "-std=c++17", "-shared", "-fPIC", str(source), "-o", str(tmp)], check=True
        )
        tmp.replace(target)
    return bind_planner(ct.CDLL(str(target)))


def bind_planner(lib):
    ptr, i, f = ct.c_void_p, ct.c_int, ct.c_float
    lib.cache_new.argtypes, lib.cache_new.restype = [i], ptr
    lib.cache_delete.argtypes = [ptr]
    lib.cache_step.argtypes = [ptr, i, ptr, i, ptr, f, ptr, ptr]
    lib.visit_plan.argtypes = [ptr, i, i, i, ptr, ptr, ptr, ptr, ptr, i, ptr, i, f, ptr, ptr]
    lib.field_config.argtypes = [ptr, i, i, f, f, ptr, ptr, ptr]
    lib.field_observe.argtypes = [ptr, i, ptr, ptr, ptr, ptr]
    lib.field_pre.argtypes = [ptr, i, ptr, ptr]
    lib.field_replay.argtypes = [ptr, i, ptr, ptr, ptr, ptr, i, f, ptr]
    lib.family_replay.argtypes = [i, i, i, i, ptr, i, i, ptr, ptr, ptr, ptr, ptr]
    lib.field_visible.argtypes = [ptr, ptr]
    lib.field_batch_new.argtypes, lib.field_batch_new.restype = [ptr, i], ptr
    lib.field_batch_delete.argtypes = [ptr]
    lib.field_batch_misses.argtypes = [ptr]
    lib.field_batch_step.argtypes = [ptr, i, ptr, i, ptr]
    lib.cache_stats.argtypes = [ptr, ptr]
    lib.replay.argtypes = [i, i, i, i, i, ptr, ptr, ptr, i, f, ptr]
    lib.distances.argtypes = [ptr, i, i, i, ptr]
    lib.optimum.argtypes = [ptr, i, i, i, i]
    return lib
