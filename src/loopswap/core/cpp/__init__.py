"""Build a packaged host planner on demand, with atomic cache publication."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile


def build_planner(name="batch_union_planner"):
    root = Path(__file__).parent
    source = root / f"{name}.cpp"
    if source.parent != root or not source.is_file():
        raise ValueError(f"Unknown planner {name!r}")
    flags = ["-std=c++17", "-O3", "-shared", "-fPIC"]
    if name == "edge_twobank_planner":
        flags.append("-march=native")
    else:
        flags.append("-ffp-contract=off")
    digest = hashlib.sha256(repr(flags).encode())
    for path in sorted(root.glob("*")):
        if path.suffix in (".cpp", ".h"):
            digest.update(path.read_bytes())
    cache = Path(os.environ.get("LOOPSWAP_BUILD_CACHE", tempfile.gettempdir())) / f"loopswap-{os.getuid()}"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{name}-{digest.hexdigest()[:16]}.so"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            lib = Path(tmp) / target.name
            subprocess.run(["g++", *flags, str(source), "-o", str(lib)], check=True)
            lib.replace(target)
    return target
