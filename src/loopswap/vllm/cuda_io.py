"""Thin CUDA runtime bindings for pinned routing packets and expert transfers."""

import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import torch


class PageTensor(ct.Structure):
    _fields_ = [
        ("host", ct.c_void_p), ("device", ct.c_void_p), ("host_stride", ct.c_size_t),
        ("device_stride", ct.c_size_t), ("size", ct.c_size_t),
    ]


@lru_cache(maxsize=1)
def cuda_library():
    source = Path(__file__).with_suffix(".cpp")
    cuda = Path(os.environ.get("CUDA_HOME", f"/usr/local/cuda-{torch.version.cuda}"))
    key = hashlib.sha256(source.read_bytes() + str(cuda).encode()).hexdigest()[:16]
    directory = Path(tempfile.gettempdir()) / f"loopswap-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    target = directory / f"vllm-paged-cuda-{key}.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            output = Path(temp) / target.name
            libs = cuda / "lib64"
            subprocess.run([
                "c++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I", str(cuda / "include"),
                str(source), "-L", str(libs), f"-Wl,-rpath,{libs}", "-lcudart", "-o", str(output),
            ], check=True)
            output.replace(target)
    lib = ct.CDLL(str(target))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.paged_read_packet.argtypes = [ptr, ptr, ct.c_size_t, ptr, ptr]
    lib.paged_read_packet.restype = integer
    lib.paged_copy_pages.argtypes = [ptr, integer, ptr, integer, integer, ptr, integer, ptr, ptr]
    lib.paged_copy_pages.restype = integer
    lib.paged_cuda_error.argtypes = [integer]
    lib.paged_cuda_error.restype = ct.c_char_p
    return lib


def check_cuda(status, operation):
    if status:
        detail = cuda_library().paged_cuda_error(status).decode()
        raise RuntimeError(f"{operation} failed with CUDA error {status}: {detail}")
