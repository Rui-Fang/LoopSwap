"""Shared policy translation and input validation for the benchmark commands."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from .inputs import weights_from

POLICIES = {
    "Resident": "Resident",
    "Per-Layer LRU": "B0a",
    "Unified-LRU": "Unified-LRU",
    "Unified-LFU": "Unified-LFU",
    "LoopSwap": "Facility-Location",
    "LoopSwap+Prefetch": "Facility-Location",
    "LoopSwap-R": "Facility-Location",
    "Facility-Location": "Facility-Location",
    "MoCCE": "MoCCE",
    "CECAR": "CECAR-style",
    "Drop-Miss": "Drop-Miss",
    "OEA": "OEA-Std",
    "OEA-Cache": "OEA-Cache",
    "XShare": "XShare-TopK",
    "MoE-Infinity": "MoE-Infinity",
    "Pre-gated MoE": "Pre-gated MoE",
    "MoE-CORE": "MoE-CORE",
    "Belady": "Belady Oracle",
}


def policy_args(parser):
    parser.add_argument("--model", type=Path, default=os.getenv("LOOPSWAP_MODEL_DIR"))
    parser.add_argument("--policy", choices=tuple(POLICIES), default="LoopSwap")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cache-slots", type=int, default=16, help="Slots per physical layer")
    parser.add_argument("--lam", type=float, default=0.0, help="Price or selector strength")
    parser.add_argument("--tau", type=float, help="Drop-Miss, MoE-CORE or OEA threshold")
    parser.add_argument(
        "--eviction",
        choices=("markov", "unified_lfu", "unified_lru", "per_layer_lru"),
        default="markov",
        help="Cache eviction policy for shared-pool routers",
    )
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--weights", type=Path, help="JSON report containing 48 weights")
    weights.add_argument("--uniform-weights", action="store_true")
    parser.add_argument("--mocce-calibration", type=Path, help="JSON containing mean_logit_range")
    parser.add_argument("--coactivation", type=Path, help="MoE-Infinity neighbors and weights NPZ")
    parser.add_argument("--renewal", type=Path, help="Pre-gated MoE prior, transitions and ages NPZ")


def make_config(args, mode):
    from .vllm import SINGLE_GRAPH_POLICIES, PagingConfig
    from .vllm.markov_bridge import SELECTORS

    policy = POLICIES[args.policy]
    physical = mode != "resident_sim"
    prefetch = args.policy == "LoopSwap+Prefetch"
    graph = physical and not prefetch and policy in SINGLE_GRAPH_POLICIES
    facility = policy == "Facility-Location"
    evict = getattr(args, "eviction", "markov")
    audit = getattr(args, "audit_lp", False)
    separate = getattr(args, "separable", False)
    unbiased = getattr(args, "unbiased_score", False)
    if physical and (evict == "per_layer_lru" or unbiased):
        raise ValueError("Use resident_sim for per-layer routing comparisons or unbiased scores")
    if audit or separate or evict == "per_layer_lru":
        graph = False
    if not args.model or not args.model.is_dir():
        raise ValueError("Choose a local checkpoint with --model or LOOPSWAP_MODEL_DIR")
    if not facility and (args.weights or audit or separate or unbiased or evict == "per_layer_lru"):
        raise ValueError("Weights, per-layer eviction, unbiased scores and LP audits require a LoopSwap policy")
    evict_capable = (
        facility or policy in (*SELECTORS, "MoCCE", "CECAR-style", "Drop-Miss")
    ) and not prefetch
    if evict != "markov" and not evict_capable:
        raise ValueError("Eviction overrides require a shared-pool relaxed router")
    if prefetch and (args.lam or not physical):
        raise ValueError("LoopSwap+Prefetch requires physical serving at zero price")
    if args.tau is not None and (args.lam or args.policy not in ("OEA", "OEA-Cache", "MoE-CORE", "Drop-Miss")):
        raise ValueError("Use --tau alone for Drop-Miss, OEA or MoE-CORE thresholds")
    price = args.lam if args.tau is None else args.tau
    if (
        args.policy
        in (
            "Resident",
            "Per-Layer LRU",
            "Unified-LRU",
            "Unified-LFU",
            "MoE-Infinity",
            "Pre-gated MoE",
            "Belady",
        )
        and price
    ):
        raise ValueError("This policy preserves native routes and requires zero price")
    if (
        not graph
        and policy in ("MoE-Infinity", "Pre-gated MoE", "Belady Oracle", "Unified-LFU", "MoE-CORE")
        and args.batch_size > 4
    ):
        raise ValueError("This host baseline supports up to four requests")
    if policy == "MoCCE" and price and not args.mocce_calibration:
        raise ValueError("MoCCE requires --mocce-calibration at positive strength")
    if policy == "MoE-Infinity" and not args.coactivation:
        raise ValueError("MoE-Infinity requires --coactivation")
    if policy == "Pre-gated MoE" and not args.renewal:
        raise ValueError("Pre-gated MoE requires --renewal")
    if not graph and policy in ("MoCCE", "CECAR-style", "Drop-Miss") and args.batch_size > 4:
        raise ValueError("Use at most four requests for this host selector")
    eviction = evict if evict in ("unified_lru", "unified_lfu") else "auto"
    if not graph and policy in ("MoCCE", "CECAR-style", "Drop-Miss") and evict == "markov":
        eviction = "loopswap_ema"
    weights = weights_from(args.weights) if facility else None
    uses_tau = policy in ("MoE-CORE", "Drop-Miss")
    return PagingConfig(
        policy=policy,
        mode=mode,
        c=args.cache_slots,
        logical_batch=args.batch_size,
        checkpoint=args.model.resolve(),
        single_graph=graph,
        eviction=eviction,
        lambda_=0.0 if uses_tau else price,
        tau=price if uses_tau else 0.0,
        single_graph_weights=weights if graph else None,
        online_weights=None if graph else weights,
        layer_lru=evict == "per_layer_lru",
        separable_chi=separate,
        unbiased_score=unbiased,
        audit_dual=audit,
        prefetch_pmax=4 if prefetch else 0,
        mocce_path=args.mocce_calibration,
        coactivation_path=args.coactivation,
        renewal_path=args.renewal,
    )


def configured(parser, args, mode):
    try:
        return make_config(args, mode)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


def prepare_oracle(runtime, config, run):
    """Collect future visits in a separate native pass, outside all timing."""
    if config.policy != "Belady Oracle":
        return
    native = replace(config, policy="Unified-LRU")
    runtime.reconfigure(native)
    runtime.record_routes = True
    try:
        run()
        routes = runtime.read_routes()[48:]
        if not routes or len(routes) % 48:
            raise RuntimeError("Expected full native decode calendars after prefill")
        calendar = np.stack([groups[0] for _, groups in routes])
    finally:
        runtime.record_routes = False
        runtime.reconfigure(config)
    runtime.coordinator.set_oracle(calendar)
