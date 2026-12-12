"""LoopSwap reference algorithms. GPU integrations live in loopswap.vllm."""
from .core import MarkovCache, certificate, route, visit_weights

__version__ = "0.1.0"
__all__ = ["MarkovCache", "certificate", "route", "visit_weights"]
