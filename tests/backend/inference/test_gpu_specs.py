"""GPU spec loader + bandwidth-fabric helpers.

Locks the contract that backs the per-op timing pass's intra vs inter
bandwidth split: each SKU exposes a separate NVLink/PCIe (intra-node)
and RDMA/PCIe (inter-node) fabric, with `gpus_per_node` deciding which
one a collective takes based on its world size.

A single intra-node figure would price an EP=64 all_to_all on an
8-GPU/node SKU at 900 GB/s NVLink and under-report comm time by ~3×;
the helpers under test keep the two columns apart and label them.
"""
from __future__ import annotations

import dataclasses
import unittest
import unittest.mock

#: `dataclasses.fields` before the mutation test patches it.
_real_fields = dataclasses.fields

from backend.arch.dtypes import UnknownDtype
from backend.inference.card import Card
from backend.inference.gpu_specs import (
    GPUSpec,
    get_gpu,
    gpus_per_node,
    host_link_gbps,
    intra_bw_label,
    inter_bw_label,
    peak_flops_for_dtype,
    peak_host_link_bw_bytes_per_sec,
    peak_inter_bw_bytes_per_sec,
    peak_intra_bw_bytes_per_sec,
    ranks_per_scaleup_domain,
    load_gpu_specs,
)


class TestGPUSpecsBandwidthLanes(unittest.TestCase):
    """Per-SKU intra-node + inter-node bandwidth split."""

    def test_h100_sxm_nvlink_and_rdma(self):
        gpu = get_gpu("H100-SXM")
        self.assertIsNotNone(gpu)
        # Intra-node = NVLink 4 (per-direction: 450 GB/s = 900 GB/s
        # bidirectional aggregate halved), inter-node = RDMA CX-7
        # (400 Gbps per-direction = 50 GB/s). gpus_per_node = 8 (HGX).
        self.assertEqual(peak_intra_bw_bytes_per_sec(gpu), 450e9)
        self.assertEqual(peak_inter_bw_bytes_per_sec(gpu), 50e9)
        self.assertEqual(gpus_per_node(gpu), 8)
        self.assertEqual(intra_bw_label(gpu), "NVLink")
        self.assertEqual(inter_bw_label(gpu), "RDMA")

    def test_h100_pcie_falls_back_to_pcie_for_intra(self):
        # PCIe-form-factor SKU has no NVLink — the intra fabric degrades to
        # PCIe Gen5 x16 (64 GB/s per direction). The inter fabric is still
        # RDMA when the spec sheet lists it (H100-PCIe has CX-7 NICs).
        gpu = get_gpu("H100-PCIe")
        self.assertIsNotNone(gpu)
        self.assertEqual(peak_intra_bw_bytes_per_sec(gpu), 64e9)
        self.assertEqual(peak_inter_bw_bytes_per_sec(gpu), 50e9)
        self.assertEqual(gpus_per_node(gpu), 4)
        self.assertEqual(intra_bw_label(gpu), "PCIe")
        self.assertEqual(inter_bw_label(gpu), "RDMA")

    def test_a100_sxm_fabrics(self):
        # A100-40G-SXM: NVLink 3 intra + 200 Gb/s HDR IB inter (DGX/HGX config).
        gpu = get_gpu("A100-40G-SXM")
        self.assertIsNotNone(gpu)
        # NVLink 3 = 600 GB/s bidir agg → 300 GB/s per direction.
        self.assertEqual(peak_intra_bw_bytes_per_sec(gpu), 300e9)
        # 200 Gb/s HDR InfiniBand ÷ 8 = 25 GB/s per direction, per GPU.
        self.assertEqual(peak_inter_bw_bytes_per_sec(gpu), 25e9)

    def test_gb200_nvl72_per_gpu_domain(self):
        # GB200 NVL72: one NVLink domain spans 72 GPUs. A collective with
        # comm_world ≤ 72 stays on NVLink 5 (per-direction = 900 GB/s).
        gpu = get_gpu("GB200")
        self.assertIsNotNone(gpu)
        self.assertEqual(gpus_per_node(gpu), 72)
        self.assertEqual(peak_intra_bw_bytes_per_sec(gpu), 900e9)

    def test_gb200_host_transfers_read_c2c_not_scaleup(self):
        """GB200's host link is NVLink-C2C, not the GPU-to-GPU NVLink domain.

        The CUDA-visible GB200 GPU is one Blackwell package. Its package link
        is 900 GB/s bidirectional, so the sheet's per-direction convention
        stores 450 GB/s; the package's two internal dies are not separate SKU
        rows. A host transfer reads that; a collective still reads
        `scaleup_gbps` (900 GB/s/dir). The two questions never borrow each
        other's bandwidth.
        """
        gpu = get_gpu("GB200")
        self.assertIsNotNone(gpu)
        self.assertEqual(gpu.c2c_gbps, 450)
        self.assertEqual(host_link_gbps(gpu), 450)
        self.assertEqual(peak_host_link_bw_bytes_per_sec(gpu), 450e9)
        self.assertEqual(
            Card.at(gpu).price(gpu_memory_fraction=0.9).peak_host_bw, 450e9)
        self.assertEqual(peak_intra_bw_bytes_per_sec(gpu), 900e9)

    def test_ascend_950dt_host_link_is_pcie_not_ub(self):
        """The 950DT host link is ordinary PCIe 5.0 x16, not its UB fabric.

        `c2c_gbps` is the host-link column a host transfer reads, so it repeats
        the 64 GB/s/dir PCIe cell here. That keeps H2D/D2H from accidentally
        reading the 1000 GB/s/dir HCCS/UB scale-up fabric.
        """
        gpu = get_gpu("Ascend-950DT")
        self.assertIsNotNone(gpu)
        self.assertEqual(gpu.pcie_gbps, 64)
        self.assertEqual(gpu.c2c_gbps, 64)
        self.assertEqual(host_link_gbps(gpu), 64)
        self.assertEqual(peak_host_link_bw_bytes_per_sec(gpu), 64e9)
        self.assertEqual(
            Card.at(gpu).price(gpu_memory_fraction=0.9).peak_host_bw, 64e9)
        self.assertEqual(peak_intra_bw_bytes_per_sec(gpu), 1000e9)
        self.assertEqual(gpus_per_node(gpu), 64)
        self.assertEqual(ranks_per_scaleup_domain(gpu), 1024)

    def test_ascend_950t_memory_variants(self):
        """The 950T 96G/114G SKUs inherit the 950DT family, changing memory.

        The capacity is the SKU's own fact; compute, fabrics and the PCIe host
        link are family facts. The notes state the inheritance because no
        public full sheet for the memory variants is available.
        """
        expected = {
            "Ascend-950T-96G": 96,
            "Ascend-950T-114G": 114,
        }
        for sku, mem_gib in expected.items():
            gpu = get_gpu(sku)
            with self.subTest(sku=sku):
                self.assertIsNotNone(gpu)
                self.assertEqual(gpu.mem_gib, mem_gib)
                self.assertEqual(gpu.pcie_gbps, 64)
                self.assertEqual(gpu.c2c_gbps, 64)
                self.assertEqual(peak_host_link_bw_bytes_per_sec(gpu), 64e9)
                self.assertEqual(gpu.scaleup_gbps, 1000)
                self.assertEqual(gpus_per_node(gpu), 64)
                self.assertEqual(ranks_per_scaleup_domain(gpu), 1024)
                self.assertIn("inherited from Ascend-950DT", gpu.notes)

    def test_host_link_falls_back_to_pcie(self):
        """A card with no distinct C2C cell still has its PCIe host port.

        Host transfers are per-accelerator, not per-CPU-aggregate: a PCIe card
        reads its own x16 port, so the helper is the one place H2D/D2H asks
        for the link rather than each consumer choosing a fabric.
        """
        gpu = get_gpu("H100-PCIe")
        self.assertIsNotNone(gpu)
        self.assertIsNone(gpu.c2c_gbps)
        self.assertEqual(host_link_gbps(gpu), 64)
        self.assertEqual(peak_host_link_bw_bytes_per_sec(gpu), 64e9)

    def test_gpus_per_node_refuses_a_missing_column(self):
        """The CSV column is the declaration; there is no "typical HGX"
        number to fall back on (GB200 NVL72 is 72). Every shipped SKU
        declares it, and a missing one raises naming the SKU."""
        with self.assertRaises(ValueError):
            gpus_per_node(None)
        from backend.inference.gpu_specs import load_gpu_specs
        for gpu in load_gpu_specs():
            self.assertGreaterEqual(gpus_per_node(gpu), 1, gpu.sku)

    def test_every_sku_declares_its_device(self):
        """A framework's dispatch can be platform-gated (sglang's `_is_cuda`),
        and a framework runs on the devices its binding declares. The SKU
        sheet says which platform each card is, not its arch name; a non-CUDA
        row is the case the column exists for, and every card is a device
        some shipped framework runs on."""
        from backend.inference.framework_bindings import FRAMEWORK_BINDINGS
        from backend.inference.gpu_specs import load_gpu_specs
        served = {d for b in FRAMEWORK_BINDINGS.values() for d in b.devices}
        for gpu in load_gpu_specs():
            self.assertTrue(gpu.device, gpu.sku)
            self.assertEqual(gpu.device, gpu.device.lower(), gpu.sku)
            self.assertIn(gpu.device, served, gpu.sku)
        self.assertEqual(get_gpu("H100-SXM").device, "cuda")
        self.assertEqual(get_gpu("Ascend-910C-A3").device, "npu")
        self.assertEqual(get_gpu("Ascend-950DT").device, "npu")

    def test_every_cuda_sku_states_its_compute_capability(self):
        """A framework selects some kernels by compute capability (vLLM's
        FlashInfer MXFP8 linears: `has_device_capability(100)`); a binding's
        `when.min_compute_capability` reads it off the sheet, so every CUDA SKU
        states one, as `major.minor`. It is CUDA's fact, so a row of another
        platform states none — there is no capability to read."""
        from backend.inference.gpu_specs import load_gpu_specs
        for gpu in load_gpu_specs():
            if gpu.device != "cuda":
                self.assertEqual(gpu.compute_capability, "", gpu.sku)
                continue
            major, _, minor = gpu.compute_capability.partition(".")
            self.assertTrue(major.isdigit() and minor.isdigit(), gpu.sku)
        self.assertEqual(get_gpu("H100-SXM").compute_capability, "9.0")
        self.assertEqual(get_gpu("B200").compute_capability, "10.0")

    def test_a_cuda_row_without_a_compute_capability_is_refused(self):
        """The loader refuses a CUDA row that leaves the column empty: a new
        SKU without it would silently lose every kernel a binding selects
        by capability."""
        from backend.inference.gpu_specs import check_compute_capability
        from dataclasses import replace
        h100 = get_gpu("H100-SXM")
        check_compute_capability(h100)
        for bad in ("", "10", "ten.0"):
            with self.assertRaisesRegex(ValueError, "compute_capability"):
                check_compute_capability(replace(h100, compute_capability=bad))

    def test_a_row_without_a_memory_bandwidth_is_refused(self):
        """The loader refuses a row that leaves `mem_bw_gbps` empty, and so
        does `peak_hbm_bw` on such a card: every roofline divides a step's
        access bytes by that figure, so a blank read as "no limit" would
        price every byte at zero seconds and the card would read as
        infinitely fast. Every sheet row states one today, which is why
        `peak_hbm_bw` returning None means exactly "no card was chosen"."""
        from dataclasses import replace
        from backend.inference.gpu_specs import (
            NoPeakBandwidth, check_memory_bandwidth, peak_hbm_bw)
        h100 = get_gpu("H100-SXM")
        check_memory_bandwidth(h100)
        for bad in (None, 0.0, float("nan"), float("inf")):
            blank = replace(h100, mem_bw_gbps=bad)
            with self.assertRaisesRegex(NoPeakBandwidth, "mem_bw_gbps"):
                check_memory_bandwidth(blank)
            with self.assertRaisesRegex(NoPeakBandwidth, "H100-SXM"):
                peak_hbm_bw(blank)
        self.assertIsNone(peak_hbm_bw(None))
        for spec in load_gpu_specs():
            self.assertGreater(spec.mem_bw_gbps, 0, spec.sku)

    def test_label_helpers_empty_when_no_bw(self):
        # Defensive: with a hand-built GPU spec missing every BW column,
        # label helpers return "" rather than asserting.
        empty = GPUSpec(
            sku="x", arch="x", device="cuda", form_factor="x",
            fp32_tflops=None, tf32_tflops=None, bf16_tflops=None,
            fp16_tflops=None, int8_tops=None, fp8_tflops=None,
            fp4_tflops=None, scaleup_gbps=None, scaleup_fabric="", nvls="no",
            pcie_gbps=None, c2c_gbps=None, rdma_gbps=None,
            rdma_hop_latency_us=None,
            mem_gib=None, mem_type="", mem_bw_gbps=None, tdp_w=None,
            gpus_per_node=None,
        )
        self.assertEqual(intra_bw_label(empty), "")
        self.assertEqual(inter_bw_label(empty), "")
        self.assertIsNone(peak_intra_bw_bytes_per_sec(empty))
        self.assertIsNone(peak_inter_bw_bytes_per_sec(empty))


class TestPeakFlopsByName(unittest.TestCase):
    """Peak column choice is a dtype name, not a byte width.

    BF16 and FP16 are both 2 bytes. Mapping width → column collapsed
    them onto BF16, so an FP16 deployment on a SKU with unequal
    columns silently billed the wrong peak.
    """

    def _gpu(self, **peaks) -> GPUSpec:
        kwargs = dict(
            sku="x", arch="x", device="cuda", form_factor="x",
            fp32_tflops=None, tf32_tflops=None,
            bf16_tflops=None, fp16_tflops=None,
            int8_tops=None, fp8_tflops=None, fp4_tflops=None,
            scaleup_gbps=None, scaleup_fabric="", nvls="no", pcie_gbps=None,
            c2c_gbps=None, rdma_gbps=None, rdma_hop_latency_us=None,
            mem_gib=None, mem_type="", mem_bw_gbps=None, tdp_w=None,
        )
        kwargs.update(peaks)
        return GPUSpec(**kwargs)

    def test_bf16_and_fp16_read_different_columns(self):
        gpu = self._gpu(bf16_tflops=100, fp16_tflops=200)
        self.assertEqual(peak_flops_for_dtype(gpu, "BF16"), 100e12)
        self.assertEqual(peak_flops_for_dtype(gpu, "FP16"), 200e12)
        self.assertEqual(peak_flops_for_dtype(gpu, "F16"), 200e12)

    def test_matched_precision_picks_fp4_fp8_bf16(self):
        gpu = self._gpu(fp4_tflops=800, fp8_tflops=400, bf16_tflops=100)
        self.assertEqual(peak_flops_for_dtype(gpu, "FP4"), 800e12)
        self.assertEqual(peak_flops_for_dtype(gpu, "FP8"), 400e12)
        self.assertEqual(peak_flops_for_dtype(gpu, "BF16"), 100e12)

    def test_missing_column_is_none_not_bf16_fallback(self):
        gpu = get_gpu("A100-80G-SXM")
        self.assertIsNotNone(gpu)
        self.assertIsNone(peak_flops_for_dtype(gpu, "FP8"))
        self.assertEqual(peak_flops_for_dtype(gpu, "BF16"), 312e12)

    def test_scale_dtype_has_no_mma_column(self):
        gpu = self._gpu(bf16_tflops=100)
        with self.assertRaises(UnknownDtype):
            peak_flops_for_dtype(gpu, "F8_E8M0")


class TestGPUSpecsLoader(unittest.TestCase):
    """CSV parsing + dataclass shape — guard the column contract."""

    def test_every_sku_has_gpus_per_node(self):
        # Either populated, or None (helper fallback to 8 kicks in).
        # Catches the case where a CSV column drift loses the column.
        for g in load_gpu_specs():
            # gpus_per_node should resolve to a positive int.
            self.assertGreater(gpus_per_node(g), 0)

    def test_every_row_states_the_fabric_inside_its_node(self):
        """What lets a fabric handed no bandwidth at all mean "no card's
        fabric was read" (`comm_cost.Fabric.bandwidth`): no row can be that
        fabric, because the loader refuses one that states neither a
        scale-up link nor PCIe."""
        from dataclasses import replace
        from backend.inference.gpu_specs import (
            NoFabricBandwidth, check_node_fabric, peak_intra_bw_bytes_per_sec)
        for spec in load_gpu_specs():
            check_node_fabric(spec)
            self.assertGreater(peak_intra_bw_bytes_per_sec(spec), 0, spec.sku)
        blank = replace(get_gpu("A100-40G-PCIe"), pcie_gbps=None)
        with self.assertRaisesRegex(NoFabricBandwidth, "A100-40G-PCIe"):
            check_node_fabric(blank)

    def test_the_loader_refuses_a_row_that_states_no_fabric_at_all(self):
        """A row with no bandwidth inside its node and none between nodes
        is the one fabric `comm_cost.Fabric.bandwidth` reads as "no times
        were asked for" -- so it must never be a card. Asked of the loader
        itself, reading a sheet, not of the check alone: a check nobody
        calls at load would leave the reading open.

        The control rows load from the same file: the sheet as it is, and a
        row that states its node's fabric and leaves the link between nodes
        out, which a card may do."""
        import csv
        import io
        import tempfile
        from pathlib import Path
        from unittest import mock
        from backend.inference import gpu_specs as gs

        with open(gs._CSV_PATH, encoding="utf-8", newline="") as f:
            header = next(csv.reader(f))
            rows = list(csv.DictReader(io.StringIO(
                ",".join(header) + "\n" + f.read())))
        base = next(r for r in rows if r["sku"] == "A100-40G-PCIe")
        node_only = {**base, "sku": "Node-Fabric-Only", "rdma_gbps": "",
                     "rdma_hop_latency_us": ""}
        no_fabric = {**node_only, "sku": "No-Fabric-At-All",
                     "scaleup_gbps": "", "scaleup_fabric": "",
                     "pcie_gbps": ""}

        def load(extra):
            with tempfile.TemporaryDirectory() as tmp:
                sheet = Path(tmp) / "gpu_specs.csv"
                with open(sheet, "w", encoding="utf-8", newline="") as out:
                    w = csv.DictWriter(out, fieldnames=header)
                    w.writeheader()
                    w.writerows([*rows, *extra])
                with mock.patch.object(gs, "_CSV_PATH", str(sheet)):
                    return gs.load_gpu_specs.__wrapped__()

        self.assertEqual(len(load([])), len(rows))
        self.assertIn("Node-Fabric-Only",
                      [g.sku for g in load([node_only])])
        with self.assertRaises(gs.NoFabricBandwidth) as refused:
            load([no_fabric])
        self.assertIn("No-Fabric-At-All", str(refused.exception))
        self.assertEqual(refused.exception.field, "scaleup_gbps")

    def test_an_rdma_link_is_stated_whole_or_not_at_all(self):
        # Traffic that leaves a card's scale-up domain is priced against
        # the RDMA columns and nothing else (PCIe is intra-node). A row
        # states a positive per-direction GB/s and the hop that goes with
        # it, or leaves both empty -- and then whatever would cross that
        # link is refused by name (`NoFabricBandwidth`), not priced. A rate
        # without its hop, or a hop left behind by a removed rate, is
        # neither.
        unstated = []
        for g in load_gpu_specs():
            with self.subTest(sku=g.sku):
                if g.rdma_gbps is None:
                    self.assertIsNone(g.rdma_hop_latency_us)
                    unstated.append(g.sku)
                    continue
                self.assertGreater(float(g.rdma_gbps), 0.0)
                self.assertIsNotNone(g.rdma_hop_latency_us)
        # The one row whose NIC has never been observed carrying traffic.
        # A row joining it is a decision, not a blank someone forgot.
        self.assertEqual(unstated, ["Ascend-910C-A3"])

    def test_no_sku_prices_bf16_and_fp16_differently(self):
        """The premise behind serving a float32 checkpoint at ONE dtype.

        vLLM and sglang disagree about which 16-bit float a non-gemma
        float32 checkpoint is loaded at — bfloat16 and float16 respectively
        (`dtypes.served_dtype`) — and the model answers bfloat16 for both.
        That is only unobservable while the two dtypes are the same width
        (they are, by the dtype table) AND read the same GPU peak, which is
        a property of this CSV and was not checked anywhere. A SKU whose
        two columns differ makes the single answer a wrong number on one of
        the two frameworks, and the fix is then a framework dimension on
        the walk, not a new row here.

        `peak_flops_for_dtype` deliberately keeps the two columns apart
        (`TestPeakFlopsByName`); this says the catalog never uses that.
        """
        for g in load_gpu_specs():
            with self.subTest(sku=g.sku):
                self.assertEqual(
                    peak_flops_for_dtype(g, "BF16"),
                    peak_flops_for_dtype(g, "F16"),
                    f"{g.sku} prices BF16 and FP16 differently, so "
                    f"`dtypes.served_dtype` answering one dtype for both "
                    f"frameworks is now observable on this SKU")

    def test_catalog_lists_the_touchstone_skus(self):
        skus = {g.sku for g in load_gpu_specs()}
        # Should include the SKUs the cost model is regularly tested
        # against — touchstones for "did the CSV silently shrink".
        for sku in ("H100-SXM", "H200", "A100-80G-SXM", "B200", "GB200",
                    "Ascend-950T-96G", "Ascend-950T-114G"):
            self.assertIn(sku, skus)


class TestEveryColumnIsClassified(unittest.TestCase):
    """Every column of the sheet says what it changes: a WALK, a PRICE, or
    nothing.

    The gate that holds the one-keyed-walk split up. A card enters a walk
    as its environment (`framework_bindings.CardEnvironment`), and a store
    of walks is partitioned by its key, so a sheet column a walk reads with
    nobody having declared it a walk fact leaves that environment too
    coarse and every reuse across the cards it calls alike publishes one
    card's rows as another's (the two times that shipped are now refused
    by a walk's recorded decisions, `capacity.walks_on`). The
    classification is checked at load by
    `framework_bindings._check_card_fact_classification`; this test adds a
    column to `GPUSpec` and shows the check goes red for it.
    """

    def _classification(self):
        from backend.inference import framework_bindings as fb
        from backend.inference import gpu_specs as gs
        return (fb, gs, fb._card_walk_columns(), set(gs.PRICE_COLUMNS),
                set(gs.DESCRIPTIVE_COLUMNS))

    def test_the_sheet_is_covered_today(self):
        fb, gs, walk, price, descriptive = self._classification()
        columns = {f.name for f in dataclasses.fields(gs.GPUSpec)}
        self.assertEqual(columns - walk - price - descriptive, set())
        # "descriptive-only" is a claim that nothing reads it.
        self.assertEqual(descriptive & (walk | price), set())
        # The walk half is derived, not listed: the dispatch's own card
        # keys and the peak columns the sheet's naming law gives.
        self.assertEqual(walk, (set(fb.DispatchCondition.CARD_KEYS.values())
                                & columns) | set(gs.PEAK_COLUMNS.values()))

    def test_a_new_column_fails_at_load(self):
        """Mutation proof: a field added to `GPUSpec` and classified
        nowhere is refused, naming the column and the three buckets. The
        mutation is a real dataclass with the extra column, so it does not
        depend on how the checker imported `dataclasses.fields`."""
        fb, gs, _walk, _price, _descriptive = self._classification()
        mutated = dataclasses.make_dataclass(
            "GPUSpecPlusOne", [("sparsity_tops", "Optional[float]", None)],
            bases=(gs.GPUSpec,))
        with unittest.mock.patch.object(gs, "GPUSpec", mutated), \
                self.assertRaises(ValueError) as caught:
            fb._check_card_fact_classification()
        message = str(caught.exception)
        self.assertIn("sparsity_tops", message)
        self.assertIn("PRICE_COLUMNS", message)
        self.assertIn("DESCRIPTIVE_COLUMNS", message)
        # And it passes again once the new column says what it changes.
        with unittest.mock.patch.object(gs, "GPUSpec", mutated), \
                unittest.mock.patch.object(
                    gs, "PRICE_COLUMNS",
                    frozenset({*gs.PRICE_COLUMNS, "sparsity_tops"})):
            fb._check_card_fact_classification()

    def test_a_descriptive_column_a_peak_starts_reading_fails(self):
        """The other half of the mutation: a column declared
        descriptive-only that a dtype row then declares a peak for. The
        claim "nothing reads it" is refused rather than left standing —
        `tf32_tflops` is the live case (no `arch.dtypes` row declares
        `tf32`, so no peak can select that column)."""
        fb, gs, _walk, _price, _descriptive = self._classification()
        self.assertIn("tf32_tflops", gs.DESCRIPTIVE_COLUMNS)
        self.assertNotIn("tf32", gs.PEAK_COLUMNS)
        with unittest.mock.patch.object(
                gs, "PEAK_COLUMNS",
                {**gs.PEAK_COLUMNS, "tf32": "tf32_tflops"}), \
                self.assertRaises(ValueError) as caught:
            fb._check_card_fact_classification()
        self.assertIn("tf32_tflops", str(caught.exception))
        self.assertIn("descriptive", str(caught.exception))

    def test_a_dispatch_key_the_sheet_cannot_answer_fails(self):
        """A `when:` key classified as a card fact that reads a
        `ServingDeployment` field the sheet has no column for: the card's
        environment would carry a fact no row states."""
        fb, _gs, _walk, _price, _descriptive = self._classification()
        with unittest.mock.patch.object(
                fb.DispatchCondition, "CARD_KEYS",
                {**fb.DispatchCondition.CARD_KEYS,
                 "min_pcie_generation": "pcie_generation"}), \
                self.assertRaises(ValueError) as caught:
            fb._card_walk_columns()
        self.assertIn("pcie_generation", str(caught.exception))

    def test_a_cards_environment_is_its_walk_columns_and_nothing_else(self):
        """The fourth assertion on the split: what a serving build asks of
        a card is its environment (`CardEnvironment`: capability, device,
        peak columns), and that environment is read off exactly the walk
        columns (`_card_walk_columns`: the dispatch's `CARD_KEYS` columns
        and the peak columns' presence) — two sheet cards share one where
        they agree on every walk column, and no further; its key
        (`CardEnvironment.key`, what a store of walks is partitioned by)
        tells environments apart exactly as they differ. A build reused
        across one environment is therefore reused across cards that
        answer every card question alike, and a price column moves no
        environment.

        The facts the cards are compared on are assembled here from the
        declarations (`CARD_KEYS`, `peak_families`), not through
        `CardEnvironment.of`, so the two roads can disagree."""
        from backend.inference import framework_bindings as fb
        from backend.inference.gpu_specs import load_gpu_specs, peak_families

        dispatch_columns = sorted(set(fb.DispatchCondition.CARD_KEYS.values()))

        def walk_facts(gpu):
            return (tuple((column, (getattr(gpu, column) or "").lower()
                           or None) for column in dispatch_columns),
                    peak_families(gpu))

        cards = list(load_gpu_specs())
        environments = {fb.CardEnvironment.of(gpu) for gpu in cards}
        self.assertGreater(len(environments), 1)
        self.assertLess(len(environments), len(cards))
        for left in cards:
            for right in cards:
                same = fb.CardEnvironment.of(left) == fb.CardEnvironment.of(
                    right)
                self.assertEqual(walk_facts(left) == walk_facts(right), same,
                                 (left.sku, right.sku))
                self.assertEqual(fb.CardEnvironment.of(left).key()
                                 == fb.CardEnvironment.of(right).key(), same,
                                 (left.sku, right.sku))
        # A column outside the walk half moves no environment.
        walk = fb._card_walk_columns()
        h100 = next(gpu for gpu in cards if gpu.sku == "H100-SXM")
        for column in (f.name for f in dataclasses.fields(h100)):
            if column in walk:
                continue
            moved = dataclasses.replace(h100, **{column: None})
            self.assertEqual(fb.CardEnvironment.of(moved),
                             fb.CardEnvironment.of(h100), column)
        # And each dispatch column does move it.
        for column in dispatch_columns:
            moved = dataclasses.replace(h100, **{column: None})
            self.assertNotEqual(fb.CardEnvironment.of(moved),
                                fb.CardEnvironment.of(h100), column)

if __name__ == "__main__":
    unittest.main()
