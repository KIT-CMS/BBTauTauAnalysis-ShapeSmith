"""Fake-factor fractions per NN category and NN score (v8 spec V37: NV4b, way B, user decision of 2026-11-27).

The fake factor of a fake tau is sum_p f_p FF_p. The inclusive payload measures the fractions f_p in (n_jets x mt_1)
for et/mt and (n_jets x m_vis) for tt (ff_measurement, process_fractions{s}). As in the legacy KIT fake-factor
application (KIT-CMS/fake-factor-application 7191e57: the fractions of the event's NN category, <ch>_max_index, binned
in the NN score among others), this module measures them per category of each NN model and per bin of its score,
with the definitions of the inclusive measurement (shapesmith Measure.fractions): in the anti-isolated region of a
leg, QCD = data - the processes the inclusive measurement subtracts (negative bins 0), ttbar = TTJ and, in the W
variant of et and mt, Wjets = W; each over their sum; frac_<p>_up/down: the yield of p moved by its statistical
uncertainty and clipped at 0.

Run (switch ff_fraction_regions, mc mode with the NN friend, scripts/ff_nn_fractions.py):
- regions ff_fraction_ar (et, mt) and ff_fraction_ar_1/_2 (tt: the leading or the subleading tau anti-isolated, the
  other isolated), the fraction regions of the inclusive measurement (tt_fraction_region application), unweighted;
- variables FFfrac_<prefix><k>: the score <prefix>predicted_max_value of the events of class k of the model, in fine
  bins (below the axis otherwise);
- variables FFfrac_incl<s>_<j>: the binned variable of the inclusive fractions of leg <s> in its split category j, in
  the edges of the inclusive payload (ff_fraction_payload), to check the run against that payload.

Payload (CROWN bbtautau ff_payloads, the contract of v8 spec V37): per FF variant, payload era and channel one file
fractions_<prefix><channel>.json.gz per model with process_fractions{s} of each leg; inputs process,
<prefix>predicted_class, <prefix>predicted_max_value, the real inputs of the inclusive fractions, syst; syst ->
process -> binning in the class (edges -1.5 ... K - 0.5, flow error) whose class -1 (outside the NN gate) holds the
inclusive node and whose classes 0..K-1 a binning in the score (flow clamp).
"""
from __future__ import annotations

import gzip
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shapesmith.model import AnalysisError, Region, Variable

from bbtautau_shapesmith import cuts
from bbtautau_shapesmith.constants import LT_CHANNELS, NN_CLASS_COLUMN, NN_SCORE_COLUMN, TAU_LEGS
from bbtautau_shapesmith.variables import NN_FINE_BINNING

# the payload label of each fraction process (shapesmith payload.FRACTION_PROCESSES) in TauFakeFactors' order
FRACTION_LABELS = {"QCD": "QCD", "Wjets": "Wjets", "ttbar_J": "ttbar"}
# the score bins of a category: at most MAX_BINS, each with at least MIN_DATA data events of the region
MAX_BINS = 4
MIN_DATA = 200.0
BELOW_AXIS = 1000.0


def legs(channel: str) -> tuple[tuple[int, str], ...]:
    """(tau leg, suffix of its payload names) of every fake-factor leg of a channel."""
    return tuple(zip(TAU_LEGS[channel], ("", "_subleading")))


def region_name(channel: str, leg: int) -> str:
    return "ff_fraction_ar" if channel in LT_CHANNELS else f"ff_fraction_ar_{leg}"


def tau_id(channel: str, anti_isolated: tuple[int, ...]) -> str:
    """The tau ID cut with the legs of `anti_isolated` anti-isolated and the others isolated (ff_measurement.tau_id)."""
    return " & ".join(cuts.anti_isolated(leg) if leg in anti_isolated else cuts.isolated(leg) for leg in TAU_LEGS[channel])


def regions(channel: str) -> tuple[Region, ...]:
    """The unweighted fraction region of every leg (the regions process_fractions{s}_ar of ff_measurement.leg_regions
    with tt_fraction_region application: genuine taus keep their weights, as in the inclusive measurement)."""
    return tuple(Region(region_name(channel, leg), replace_cuts={"tau_iso": tau_id(channel, (leg,))}) for leg, _ in legs(channel))


def score_variable(prefix: str, index: int) -> str:
    return f"FFfrac_{prefix}{index}"


def inclusive_variable(suffix: str, category: int) -> str:
    return f"FFfrac_incl{suffix}_{category}"


def _below_axis(expr: str, hidden: str) -> str:
    return f"{expr} - {BELOW_AXIS!r} * ({hidden})"


def _read(path: str | Path) -> dict:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)


@dataclass(frozen=True)
class InclusiveFractions:
    """The inclusive fractions of one leg as the payload holds them: the correction (JSON), its real inputs (the
    binned variable and the split variable), the split edges and the edges of the binned variable per split category."""

    correction: dict
    binned: str
    split: str
    split_edges: tuple[float, ...]
    edges: tuple[tuple[float, ...], ...]

    @property
    def real_inputs(self) -> list[dict]:
        return [i for i in self.correction["inputs"] if i["type"] != "string"]

    def leaf(self, key: str, process: str) -> dict:
        """The node below syst `key` and process `process` (the split binning)."""
        for entry in self.correction["data"]["content"]:
            if entry["key"] == key:
                for item in entry["value"]["content"]:
                    if item["key"] == process:
                        return item["value"]
        raise AnalysisError(f"{self.correction['name']}: no node for syst {key} and process {process}")

    @property
    def syst_keys(self) -> list[str]:
        return [entry["key"] for entry in self.correction["data"]["content"]]

    @property
    def processes(self) -> list[str]:
        return [item["key"] for item in self.correction["data"]["content"][0]["value"]["content"]]


def inclusive_fractions(path: str | Path, suffix: str) -> InclusiveFractions:
    """process_fractions{suffix} of a fake_factors_<channel>.json.gz, checked for the structure the inclusive
    measurement writes: syst -> process -> split binning -> binned variable."""
    name = f"process_fractions{suffix}"
    corrections = {c["name"]: c for c in _read(path)["corrections"]}
    if name not in corrections:
        raise AnalysisError(f"{path}: no correction {name}")
    correction = corrections[name]
    names = [i["name"] for i in correction["inputs"]]
    if len(names) != 4 or names[0] != "process" or names[-1] != "syst":
        raise AnalysisError(f"{path} {name}: inputs {names}, expected process, <variable>, <split>, syst")
    leaf = correction["data"]["content"][0]["value"]["content"][0]["value"]
    if leaf.get("nodetype") != "binning" or leaf["input"] != names[2]:
        raise AnalysisError(f"{path} {name}: the node below syst and process is not a binning in {names[2]}")
    edges = []
    for inner in leaf["content"]:
        if inner.get("nodetype") != "binning" or inner["input"] != names[1]:
            raise AnalysisError(f"{path} {name}: a split category is not a binning in {names[1]}")
        edges.append(tuple(float(e) for e in inner["edges"]))
    return InclusiveFractions(correction, names[1], names[2], tuple(float(e) for e in leaf["edges"]), tuple(edges))


def variables(channel: str, prefixes: Sequence[str], n_classes: int, payload: str | Path | None) -> dict[str, Variable]:
    """The variables of the module docstring: the score per class of every model, and with the inclusive payload of
    the channel the inclusive check variables of every leg."""
    fine = tuple(NN_FINE_BINNING)
    result = {}
    for prefix in prefixes:
        for index in range(n_classes):
            name = score_variable(prefix, index)
            result[name] = Variable(name, _below_axis(f"{prefix}{NN_SCORE_COLUMN}", f"{prefix}{NN_CLASS_COLUMN} != {index}"), fine)
    if payload is not None:
        for _, suffix in legs(channel):
            inclusive = inclusive_fractions(payload, suffix)
            for j, edges in enumerate(inclusive.edges):
                low, high = inclusive.split_edges[j], inclusive.split_edges[j + 1]
                hidden = f"~(({inclusive.split} >= {low!r}) & ({inclusive.split} < {high!r}))"
                name = inclusive_variable(suffix, j)
                result[name] = Variable(name, _below_axis(inclusive.binned, hidden), edges)
    return result


# -- the measurement ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Yields:
    """Weighted yields per bin and their variances (sum of squared weights)."""

    values: np.ndarray
    variances: np.ndarray

    def __add__(self, other: Yields) -> Yields:
        return Yields(self.values + other.values, self.variances + other.variances)

    def __sub__(self, other: Yields) -> Yields:
        return Yields(self.values - other.values, self.variances + other.variances)

    def shifted(self, sigmas: float) -> Yields:
        """Moved by `sigmas` times the error and clipped at 0 (shapesmith Hist.shifted, TauFakeFactors' AddError)."""
        errors = np.sqrt(self.variances)
        values = np.maximum(0.0, self.values + sigmas * errors)
        return Yields(values, np.where(values > 0, errors, 0.0) ** 2)

    def zeroed(self) -> Yields:
        """Negative bins set to 0, the variances kept (Hist.with_negative_bins_zeroed)."""
        return Yields(np.maximum(self.values, 0.0), self.variances)

    def rebinned(self, fine_edges: Sequence[float], edges: Sequence[float]) -> Yields:
        return Yields(rebin(self.values, fine_edges, edges), rebin(self.variances, fine_edges, edges))


def rebin(values: np.ndarray, fine_edges: Sequence[float], edges: Sequence[float]) -> np.ndarray:
    """The sums of `values` (per fine bin) in the bins of `edges`, which must be fine edges."""
    fine = np.asarray(fine_edges, dtype=float)
    index = []
    for edge in edges:
        match = np.flatnonzero(np.isclose(fine, edge, rtol=0.0, atol=1e-9))
        if len(match) != 1:
            raise AnalysisError(f"edge {edge} is not an edge of the fine binning")
        index.append(int(match[0]))
    return np.array([values[a:b].sum() for a, b in zip(index[:-1], index[1:])])


def equipopulated_edges(fine_edges: Sequence[float], counts: np.ndarray, max_bins: int = MAX_BINS, min_count: float = MIN_DATA) -> tuple[float, ...]:
    """Edges on the fine edges with about equal `counts` per bin: max_bins bins, fewer if a bin would hold less than
    min_count, at least one (the full range)."""
    fine = [float(e) for e in fine_edges]
    total = float(np.sum(counts))
    n = int(max(1, min(max_bins, total // min_count))) if total > 0 else 1
    cumulative = np.cumsum(counts)
    edges = [fine[0]]
    for k in range(1, n):
        # the first fine edge at which the cumulative count reaches k/n of the total
        position = int(np.searchsorted(cumulative, k * total / n, side="left")) + 1
        edge = fine[min(position, len(fine) - 1)]
        if edge > edges[-1] and edge < fine[-1]:
            edges.append(edge)
    edges.append(fine[-1])
    return tuple(edges)


def fraction_values(data: Yields, subtract: Sequence[Yields], ttbar: Yields, wjets: Yields | None) -> dict[str, dict[str, np.ndarray]]:
    """{variation: {payload process: fractions}} as shapesmith Measure.fractions: nominal and frac_<p>_up/down for p
    in QCD, (Wjets,) ttbar_J."""
    qcd = data
    for process in subtract:
        qcd = qcd - process
    hists = {"QCD": qcd.zeroed(), **({"Wjets": wjets} if wjets is not None else {}), "ttbar_J": ttbar}
    variations = {"nominal": hists}
    for varied in hists:
        variations[f"frac_{varied}_up"] = {**hists, varied: hists[varied].shifted(1.0)}
        variations[f"frac_{varied}_down"] = {**hists, varied: hists[varied].shifted(-1.0)}
    result = {}
    for variation, shifted in variations.items():
        total = sum(h.values for h in shifted.values())
        result[variation] = {
            FRACTION_LABELS[process]: np.divide(h.values, total, out=np.zeros_like(total), where=total != 0) for process, h in shifted.items()
        }
    return result


@dataclass(frozen=True)
class ClassFractions:
    """The fractions of one NN class: score edges and {variation: {payload process: values per score bin}}."""

    edges: tuple[float, ...]
    values: Mapping[str, Mapping[str, np.ndarray]]


def _binning(variable: str, edges: Sequence[float], content: list, flow: str) -> dict:
    return {"nodetype": "binning", "input": variable, "edges": [float(e) for e in edges], "content": content, "flow": flow}


def model_correction(inclusive: InclusiveFractions, prefix: str, classes: Sequence[ClassFractions], version: int = 1) -> dict:
    """process_fractions{s} of a model (module docstring): the inclusive node for class -1, the score binning of each
    class; the syst keys and processes of the inclusive correction."""
    name = inclusive.correction["name"]
    keys = inclusive.syst_keys
    variations = {key[len(name):] for key in keys}
    for k, fractions in enumerate(classes):
        if set(fractions.values) != variations:
            raise AnalysisError(f"{name} {prefix} class {k}: variations {sorted(fractions.values)}, the inclusive ones are {sorted(variations)}")
        for variation, values in fractions.values.items():
            if set(values) != set(inclusive.processes):
                raise AnalysisError(f"{name} {prefix} class {k} {variation}: processes {sorted(values)}, the inclusive ones are {sorted(inclusive.processes)}")
    class_edges = [k - 0.5 for k in range(-1, len(classes) + 1)]

    def by_process(key: str) -> dict:
        variation = key[len(name):]
        return {"nodetype": "category", "input": "process", "content": [
            {"key": process, "value": _binning(f"{prefix}{NN_CLASS_COLUMN}", class_edges, [
                inclusive.leaf(key, process),
                *(_binning(f"{prefix}{NN_SCORE_COLUMN}", c.edges, [float(v) for v in c.values[variation][process]], "clamp") for c in classes),
            ], "error")} for process in inclusive.processes
        ]}

    nominal = f"{name}nominal"
    if nominal not in keys:
        raise AnalysisError(f"{name}: the inclusive correction has no key {nominal}")
    inputs = [
        {"name": "process", "type": "string", "description": "the fake-factor process"},
        {"name": f"{prefix}{NN_CLASS_COLUMN}", "type": "real", "description": "NN class of the model, -1 outside its gate"},
        {"name": f"{prefix}{NN_SCORE_COLUMN}", "type": "real", "description": "NN score of the class"},
        *[{k: v for k, v in i.items()} for i in inclusive.real_inputs],
        {"name": "syst", "type": "string", "description": "the variation"},
    ]
    return {
        "name": name,
        "description": (f"{inclusive.correction.get('description', name)} Per NN category and score of the model {prefix} "
                        "(v8 spec V37); class -1 (outside the NN gate): the inclusive fractions."),
        "version": version,
        "inputs": inputs,
        "output": {"name": "fraction", "type": "real"},
        "data": {"nodetype": "category", "input": "syst", "content": [{"key": key, "value": by_process(key)} for key in keys], "default": by_process(nominal)},
    }


def correction_set(corrections: Sequence[dict], description: str) -> dict:
    return {"schema_version": 2, "description": description, "corrections": list(corrections)}


def write(path: str | Path, content: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as handle:
        json.dump(content, handle)
    return path


def file_name(prefix: str, channel: str) -> str:
    return f"fractions_{prefix}{channel}.json.gz"
