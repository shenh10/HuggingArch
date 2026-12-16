"""One GPU, as an object, with its two views.

A card was four field bags and a handful of free functions: the sheet row
(`gpu_specs.GPUSpec`), its walk facts, its memory and peaks
(`capacity._CardStamp`, `capacity._GpuRooflines`), its interconnect
(`comm_cost.Fabric`), and `_gpu_rooflines` / `topology` /
`peak_flops_for_dtype` converting between them. Callers passed PIECES — a
sku here, a `GPUSpec` there, six bandwidth fields and a topology splat
somewhere else — which is how a card came to travel separately from the
walk it was pricing, and how one card's rows came to be published as
another's (now refused by the walk's recorded decisions,
`capacity.walks_on`).

`Card` is the one way to name a card. It owns its two views and they stay
two distinct TYPES, because the whole point of the split is that one of
them may enter a key and the other may not:

  * `Card.environment` -> `CardEnvironment` — the STRUCTURAL facts: what a
    framework's dispatch reads of the card and which peak columns the sheet
    lists, as the variables a build asks. These change a walk's rows: a
    walk records the decisions it took of them, and a store of walks is
    partitioned by them (`CardEnvironment.key`).
  * `Card.price(fraction)` -> `CardPrice` — the HBM a rank budgets, the
    peaks it computes and reads at, and its fabric. These change only
    numbers, so they are substituted into an already-walked row and never
    keyed.

Which sheet column belongs to which view is checked at load, column by
column (`framework_bindings._check_card_fact_classification`): a column in
neither, and in no third descriptive-only bucket, fails the load.

`CardPrice` takes the deployment's HBM fraction because "the bytes a rank
budgets" is not a fact of the card alone. Everything past that — how those
bytes divide between weights and cache — is a fact of the deployment, and
stays in `capacity`.

This module deliberately does NOT absorb the sheet's leaf accessors
(`gpu_specs.peak_hbm_bw`, `gpus_per_node`, …). They read one column and
answer one question, they have ~160 call sites across the inference engine,
Kernel Bench and the tools, and converting them is a mechanical change with
its own re-pin. `Card` delegates to them; the places that pass a card AS A
CARD ask `Card`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from .comm_cost import Fabric
from .framework_bindings import CardEnvironment
from .gpu_specs import (GPUSpec, get_gpu, gpus_per_node, hbm_bytes,
                        inter_bw_label, intra_bw_label, peak_flops_for_dtype,
                        peak_hbm_bw, peak_host_link_bw_bytes_per_sec,
                        peak_inter_bw_bytes_per_sec,
                        peak_intra_bw_bytes_per_sec, peak_source)


@dataclass(frozen=True)
class CardPrice:
    """What a card contributes to an estimate: its PRICE, and nothing
    structural.

    How much memory a rank has and how fast it computes, reads and talks.
    Stated once because it is asked twice: when a walk is prepared on a
    card and when a prepared walk is moved to another card
    (`capacity._restamp_gpu`). The second statement of this arithmetic is
    how one card comes to be priced two ways.

    Exhaustive over the sheet's price columns, which is why the card's price
    is not only memory-and-peaks: `mem_gib` is `mem_total_bytes`,
    `mem_bw_gbps` and the peak columns are `rooflines`, `c2c_gbps` is
    `peak_host_bw`, and `scaleup_gbps` / `scaleup_fabric` / `pcie_gbps` /
    `rdma_gbps` / `nvls` / `gpus_per_node` are `fabric`. `nvls` reaches
    only the fabric, which is why the memory-and-peaks half alone was never
    the whole price and every pricing site used to assemble the other half
    itself.
    """

    card: "Card"
    #: HBM capacity, bytes.
    mem_total_bytes: float
    #: The bytes a rank budgets: its HBM times the deployment's fraction.
    usable_bytes: float

    @property
    def gpu(self) -> GPUSpec:
        """The sheet row, for a caller that still reads one column."""
        return self.card.spec

    @property
    def gpu_sku(self) -> str:
        return self.card.sku

    @property
    def peak_host_bw(self) -> Optional[float]:
        """The host link one accelerator has to its CPU, bytes/s,
        per-direction (`gpu_specs.peak_host_link_bw_bytes_per_sec`).

        Host transfers are not collectives and do not read `fabric()`: a
        GB200's C2C link and its NVLink domain are two different wires, and
        an Ascend's PCIe host port is not its UB scale-up fabric.
        """
        return peak_host_link_bw_bytes_per_sec(self.card.spec)

    def fabric(self, step_latency: float = 0.0) -> Fabric:
        """This card's interconnect at a link latency of `step_latency`
        seconds (`comm_cost.Fabric`) — the other half of this price."""
        return self.card.fabric(step_latency)

    def rooflines(self, model_dtype: str) -> "_Rooflines":
        """The peak rates and link labels an estimate publishes once per
        card, at the deployment's own dtype. Every per-op row still reads
        its own leaf's column (`Card.peak_for`); this is the figure a row
        with no dtype of its own falls back to, and the one the response
        prints beside `peak_source`."""
        gpu = self.card.spec
        return _Rooflines(
            peak_flops=peak_flops_for_dtype(gpu, model_dtype),
            peak_bw=peak_hbm_bw(gpu),
            peak_intra_bw=peak_intra_bw_bytes_per_sec(gpu),
            peak_inter_bw=peak_inter_bw_bytes_per_sec(gpu),
            gpus_per_node=gpus_per_node(gpu),
            intra_bw_label=intra_bw_label(gpu),
            inter_bw_label=inter_bw_label(gpu),
            peak_source=peak_source(gpu, model_dtype),
        )


@dataclass(frozen=True)
class _Rooflines:
    """A card's peak rates and link labels at one dtype
    (`CardPrice.rooflines`)."""
    peak_flops: Optional[float]
    peak_bw: Optional[float]
    peak_intra_bw: Optional[float]
    peak_inter_bw: Optional[float]
    gpus_per_node: int
    intra_bw_label: str
    inter_bw_label: str
    #: `"<sku>.<column>"` the dtype's peak was read from, `"unknown"` when
    #: the sheet has no column for it (A10: shown, not guessed; an estimate
    #: raises where it must price such a row).
    peak_source: str


@dataclass(frozen=True)
class Card:
    """One GPU of `gpu_specs.csv` (module docstring).

    Built through `of` so an unknown SKU, or one the sheet lists no HBM
    for, is refused where the card is named rather than where a number
    comes out short.
    """

    spec: GPUSpec

    @classmethod
    def of(cls, gpu_sku: str) -> "Card":
        """The card named `gpu_sku`, refused here if the sheet does not
        know it or lists no memory capacity for it — before a caller
        resolves a spec on its behalf."""
        gpu = get_gpu(gpu_sku)
        if gpu is None:
            raise ValueError(f"Unknown GPU SKU: {gpu_sku}")
        if hbm_bytes(gpu) is None:
            raise ValueError(f"GPU {gpu_sku} has no memory capacity on file")
        return cls(gpu)

    @classmethod
    def at(cls, gpu: Any) -> "Card":
        """The card a sheet row already in hand describes."""
        return cls(gpu)

    @property
    def sku(self) -> str:
        return self.spec.sku

    @property
    def environment(self) -> CardEnvironment:
        """This card as a build asks it (`framework_bindings.
        CardEnvironment`): every fact a dispatch or a launch's peak choice
        reads of it, the variables a walk's recorded card decisions are
        answered in."""
        return CardEnvironment.of(self.spec)

    def price(self, *, gpu_memory_fraction: float) -> CardPrice:
        """This card's PRICE when a rank budgets `gpu_memory_fraction` of
        its HBM (`CardPrice`)."""
        total = float(hbm_bytes(self.spec))
        return CardPrice(self, total, total * gpu_memory_fraction)

    def peak_for(self, dtype: str) -> Optional[float]:
        """The card's peak throughput (FLOPs/s) for the MMA family `dtype`
        computes on, or None when the sheet lists no column for it — which
        is what makes a leaf of that dtype walk weight-only."""
        return peak_flops_for_dtype(self.spec, dtype)

    def fabric(self, step_latency: float = 0.0) -> Fabric:
        """This card's interconnect, as a collective is priced on it: node
        size, each fabric's per-direction bandwidth and label, one link
        traversal's latency, and what its topology admits of a framework's
        own all-reduces.

        One statement of it. Every road that prices a walk on a card needs
        it, and each used to build its own from six loose fields plus a
        `comm_cost.topology` splat — a constructor written four times, in
        which a card whose `nvls` the sheet changed, or a fifth road that
        forgot the splat, would price its all-reduce on a fabric the others
        do not have.
        """
        return Fabric.of(self.spec, step_latency)
