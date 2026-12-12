"""Breakable and single-graph CUDA Graph expert paging for official vLLM Inkling2."""

from .routing_policies import PagingConfig


def install_paged_inkling(llm, config: PagingConfig):
    from .plugin import install_paged_inkling as install

    return install(llm, config)


def patch_sm90_compat():
    from .sm90_compat import patch_sm90_compat as patch

    patch()


def __getattr__(name: str):
    if name in ("SingleGraphPhysicalSimulator", "SingleGraphResidentSimulator", "SINGLE_GRAPH_POLICIES"):
        from . import single_graph

        return getattr(single_graph, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "PagingConfig",
    "install_paged_inkling",
    "patch_sm90_compat",
    "SingleGraphPhysicalSimulator",
    "SingleGraphResidentSimulator",
    "SINGLE_GRAPH_POLICIES",
]
