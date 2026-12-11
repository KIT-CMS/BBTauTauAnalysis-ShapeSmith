#!/usr/bin/env python3
"""The fake-factor fractions per NN category and NN score (v8 spec V37, NV4b way B; ff_nn_fractions.py) from the
control histograms of a fraction run (switch ff_fraction_regions), written as fractions_<prefix><channel>.json.gz per
fake-factor variant and payload era, next to the inclusive payload whose syst keys, processes and class -1 node they
take.

    shapesmith hist -c configs/smrun2_binned_v7b_nn_ff_fractions.yaml -s era=<era> --control --skip-systematics \\
        --channels <ch> --regions <fraction regions of ch> --variables <FFfrac_* of ch>     # per channel
    python scripts/ff_nn_fractions.py -c configs/smrun2_binned_v7b_nn_ff_fractions.yaml \\
        --variant ff=<CROWN bbtautau>/payloads/fake_factors/sm/fake-factors-2026-11-24/{year} \\
        --variant ff_w=<CROWN bbtautau>/payloads/fake_factors/sm/fake-factors-2026-11-24-w/{year} -o <output>

Per payload era (2016: both halves summed, as the inclusive payload measures them), channel, leg and model, for each
NN class: the score edges equipopulated in the data of the leg's fraction region (ff_nn_fractions.MAX_BINS bins of at
least MIN_DATA events), then the fractions of the inclusive measurement in those bins (the processes it subtracts,
ff_measurement.legs; Wjets in the ff_w variant of et and mt). Output: <output>/<variant>/<year>/<file> and
<output>/report.json, report.md with yields, fractions, statistical errors and the check of the run against the
inclusive payload (its fractions recomputed from the run in the payload's own bins; the variables FFfrac_incl*).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from shapesmith.config import load_analysis, load_config
from shapesmith.histogram import INCLUSIVE, NOMINAL_VARIATION, HistKey, HistogramSet

from bbtautau_shapesmith import ff_measurement
from bbtautau_shapesmith.constants import COMBINED_ERAS, LT_CHANNELS, TAU_CHANNELS
from bbtautau_shapesmith.ff_nn_fractions import (
    ClassFractions, Yields, correction_set, equipopulated_edges, file_name, fraction_values, inclusive_fractions, inclusive_variable,
    legs, model_correction, region_name, score_variable, write,
)
from bbtautau_shapesmith.switches import TauSwitches, parse
from bbtautau_shapesmith.variables import NN_FINE_BINNING

logger = logging.getLogger("ff_nn_fractions")
YEARS = ("2016", "2017", "2018")
VARIANTS = {"ff": False, "ff_w": True}  # -> with the W+jets fake factors in et and mt


def load(config_path: str, overrides: list[str], eras: tuple[str, ...]):
    """The summed control histograms of the fraction regions over `eras`, and the analysis of the first era."""
    total, analysis, switches = HistogramSet(), None, None
    for era in eras:
        config = load_config(config_path, [f"era={era}", *overrides])
        if analysis is None:
            analysis = load_analysis(config)
            switches = parse(TauSwitches, config.switches)
        hset = HistogramSet.load(Path(config.output_dir) / "control_shapes.root", keep=lambda key: key.region.startswith("ff_fraction_ar"))
        if not hset:
            raise SystemExit(f"{config.output_dir}/control_shapes.root has no histogram of a fraction region (switch ff_fraction_regions)")
        for key, histogram in hset.items():
            if key in total:
                total[key].add(histogram)
            else:
                total[key] = histogram.copy()
    return total, analysis, switches


def yields(hset: HistogramSet, channel: str, region: str, processes, variable: str, edges=None) -> Yields:
    """The summed yields of `processes`; a process the run has no histogram of contributes nothing (logged)."""
    values = variances = None
    for process in processes:
        h = hset.get(HistKey(channel, INCLUSIVE, process, region, NOMINAL_VARIATION, variable))
        if h is None:
            logger.debug(f"{channel} {region} {variable}: no histogram of {process}")
            continue
        h = h.rebin(edges) if edges is not None else h
        values = h.values.copy() if values is None else values + h.values
        variances = h.variances.copy() if variances is None else variances + h.variances
    if values is None:
        n = (len(edges) if edges is not None else len(NN_FINE_BINNING)) - 1
        return Yields(np.zeros(n), np.zeros(n))
    return Yields(values, variances)


def process_names(channel: str, embedding: bool, wjets: bool, suffix: str):
    """The data, the subtracted processes, ttbar and W of the inclusive measurement for a leg."""
    leg = {l.suffix: l for l in ff_measurement.legs(channel, embedding, wjets=wjets)}[suffix]
    fractions = leg.fractions
    return "data", fractions.subtract, fractions.ttbar, fractions.wjets


def measure_leg(hset, channel, suffix, region, names, prefixes, n_classes, inclusive):
    data_name, subtract, ttbar, wjets = names
    per_model, records = {}, {}
    for prefix in prefixes:
        classes, rows = [], []
        for k in range(n_classes):
            variable = score_variable(prefix, k)
            fine = yields(hset, channel, region, [data_name], variable)
            edges = equipopulated_edges(NN_FINE_BINNING, fine.values)
            data = yields(hset, channel, region, [data_name], variable, edges)
            sub = [yields(hset, channel, region, [p], variable, edges) for p in subtract]
            tt = yields(hset, channel, region, [ttbar], variable, edges)
            w = yields(hset, channel, region, [wjets], variable, edges) if wjets else None
            values = fraction_values(data, sub, tt, w)
            classes.append(ClassFractions(edges, values))
            qcd = data
            for s in sub:
                qcd = qcd - s
            rows.append({
                "class": k, "edges": list(edges), "data": data.values.tolist(), "qcd": qcd.values.tolist(), "qcd_error": np.sqrt(qcd.variances).tolist(),
                "ttbar_J": tt.values.tolist(), "ttbar_J_error": np.sqrt(tt.variances).tolist(),
                **({"Wjets": w.values.tolist(), "Wjets_error": np.sqrt(w.variances).tolist()} if w is not None else {}),
                "fractions": {p: v.tolist() for p, v in values["nominal"].items()},
                "fraction_shifts": {var: {p: v.tolist() for p, v in vals.items()} for var, vals in values.items() if var != "nominal"},
            })
        per_model[prefix] = model_correction(inclusive, prefix, classes)
        records[prefix] = rows
    return per_model, records


def inclusive_check(hset, channel, suffix, region, names, inclusive):
    """The inclusive fractions recomputed from the run in the payload's bins against the payload (nominal)."""
    data_name, subtract, ttbar, wjets = names
    result = []
    for j, edges in enumerate(inclusive.edges):
        variable = inclusive_variable(suffix, j)
        data = yields(hset, channel, region, [data_name], variable, edges)
        sub = [yields(hset, channel, region, [p], variable, edges) for p in subtract]
        tt = yields(hset, channel, region, [ttbar], variable, edges)
        w = yields(hset, channel, region, [wjets], variable, edges) if wjets else None
        run = fraction_values(data, sub, tt, w)["nominal"]
        payload = {p: inclusive.leaf(f"{inclusive.correction['name']}nominal", p)["content"][j]["content"] for p in inclusive.processes}
        result.append({"split_category": j, "edges": list(edges), "data": data.values.tolist(),
                       "run": {p: v.tolist() for p, v in run.items()}, "payload": payload,
                       "max_abs_diff": max(float(np.max(np.abs(np.asarray(run[p]) - np.asarray(payload[p])))) for p in inclusive.processes)})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("-s", "--set", action="append", default=[], help="config override key=value (as shapesmith -s)")
    parser.add_argument("--variant", action="append", required=True, help="<ff|ff_w>=<inclusive payload directory with {year}>")
    parser.add_argument("--years", nargs="+", default=list(YEARS))
    parser.add_argument("--channels", nargs="+", default=list(TAU_CHANNELS))
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    variants = dict(item.split("=", 1) for item in args.variant)
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise SystemExit(f"unknown variants {sorted(unknown)}, known: {sorted(VARIANTS)}")
    output = Path(args.output)
    report = []
    for year in args.years:
        eras = COMBINED_ERAS.get(year, (year,))
        hset, analysis, switches = load(args.config, args.set, eras)
        prefixes = list(switches.nn_friend_prefixes or [switches.nn_prefix])
        n_classes = len(switches.nn_classes)
        for variant, directory in variants.items():
            wjets = VARIANTS[variant]
            for channel in args.channels:
                payload = Path(directory.replace("{year}", year)) / f"fake_factors_{channel}.json.gz"
                corrections = {prefix: [] for prefix in prefixes}
                for leg, suffix in legs(channel):
                    region = region_name(channel, leg)
                    inclusive = inclusive_fractions(payload, suffix)
                    names = process_names(channel, switches.embedded(channel), wjets and channel in LT_CHANNELS, suffix)
                    per_model, records = measure_leg(hset, channel, suffix, region, names, prefixes, n_classes, inclusive)
                    check = inclusive_check(hset, channel, suffix, region, names, inclusive)
                    for prefix in prefixes:
                        corrections[prefix].append(per_model[prefix])
                        report.append({"year": year, "variant": variant, "channel": channel, "leg": suffix or "leading", "prefix": prefix,
                                       "classes": records[prefix], "subtract": list(names[1])})
                    report.append({"year": year, "variant": variant, "channel": channel, "leg": suffix or "leading", "inclusive_check": check})
                    worst = max(c["max_abs_diff"] for c in check)
                    logger.info(f"{year} {variant} {channel} {suffix or 'leading'}: inclusive fractions of the run vs the payload, max |diff| {worst:.4f}")
                for prefix, items in corrections.items():
                    path = write(output / variant / year / file_name(prefix, channel), correction_set(
                        items, f"Fake-factor fractions per NN category and score of {prefix} ({variant}, {year}, {channel}); v8 spec V37."))
                    logger.info(f"wrote {path}")
    (output / "report.json").write_text(json.dumps(report, indent=1))
    (output / "report.md").write_text("\n".join(summary(report)) + "\n")


def summary(report: list[dict]) -> list[str]:
    lines = ["# Fake-factor fractions per NN category and score (v8 spec V37)", ""]
    for entry in report:
        head = f"{entry['year']} {entry['variant']} {entry['channel']} {entry['leg']}"
        if "inclusive_check" in entry:
            worst = max(c["max_abs_diff"] for c in entry["inclusive_check"])
            lines.append(f"- {head}: inclusive fractions of the run against the payload, max |diff| {worst:.4f}")
            continue
        lines += ["", f"## {head} {entry['prefix']}", "", "| class | edges | data | ttbar fraction | QCD fraction |", "|---|---|---|---|---|"]
        for row in entry["classes"]:
            fmt = lambda v: " ".join(f"{x:.3f}" for x in v)
            lines.append(f"| {row['class']} | {fmt(row['edges'])} | {' '.join(f'{x:.0f}' for x in row['data'])} | {fmt(row['fractions']['ttbar'])} | {fmt(row['fractions']['QCD'])} |")
    return lines


if __name__ == "__main__":
    main()
