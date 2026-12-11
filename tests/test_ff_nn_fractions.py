"""The fake-factor fractions per NN category and score (v8 spec V37, ff_nn_fractions.py, scripts/ff_nn_fractions.py)
and the jet fakes that read the fake factors of an NN model (switch ff_nn_fractions)."""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from shapesmith.histogram import INCLUSIVE, NOMINAL_VARIATION, HistKey, Histogram, HistogramSet
from shapesmith.model import AnalysisError

from bbtautau_shapesmith import ff_measurement
from bbtautau_shapesmith import ff_nn_fractions as fnf
from bbtautau_shapesmith.analysis import build, friend_columns
from bbtautau_shapesmith.switches import TauSwitches, parse
from bbtautau_shapesmith.variables import NN_FINE_BINNING
from bbtautau_shapesmith.weights import fake_factor_weight
from tests.helpers import REPO, config
from tests.test_nn_outputs import CROWN_PAYLOADS, ff_run, write_payload

CLASSES = ["HH2B2Tau", "tautau", "Top", "jetFakes", "Other"]
PREFIXES = ["nn_m3abnv1_", "nn_m0k4abnv1_"]
V7C = CROWN_PAYLOADS.parent / "fake-factors-2026-11-24"


def write_full_payload(path, channel):
    """write_payload with every syst key of the measured payloads (nominal, frac_QCD_up/down, frac_ttbar_J_up/down)."""
    import gzip
    import json
    write_payload(path, channel)
    with gzip.open(path, "rt") as handle:
        content = json.load(handle)
    for correction in content["corrections"]:
        data, name = correction["data"], correction["name"]
        nodes = {entry["key"]: entry["value"] for entry in data["content"]}
        for key in ("frac_QCD_up", "frac_QCD_down", "frac_ttbar_J_down"):
            data["content"].append({"key": f"{name}{key}", "value": nodes[f"{name}nominal"]})
    with gzip.open(path, "wt") as handle:
        json.dump(content, handle)
    return path


def _script():
    spec = importlib.util.spec_from_file_location("ff_nn_fractions_script", REPO / "scripts" / "ff_nn_fractions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fraction_run(channels=("mt", "tt"), **switches):
    embedding = [name for name in ("et", "mt") if name in channels]
    return config(channels, **{"jet_fakes": "mc", "embedding": embedding, "nn_friend": True, "nn_prefix": PREFIXES[0], "nn_friend_prefixes": PREFIXES,
                               "nn_classes": CLASSES, "fit_categories": "none", "ff_fraction_regions": True, **switches})


# -- the score edges and the fractions -----------------------------------------------------------------------------------


def test_the_score_edges_are_equipopulated():
    fine = np.linspace(0.0, 1.0, 11)
    assert fnf.equipopulated_edges(fine, np.full(10, 100.0), max_bins=4, min_count=200.0) == pytest.approx((0.0, 0.3, 0.5, 0.8, 1.0))
    assert fnf.equipopulated_edges(fine, np.full(10, 50.0), max_bins=4, min_count=200.0) == pytest.approx((0.0, 0.5, 1.0))  # 500 events: 2 bins
    assert fnf.equipopulated_edges(fine, np.full(10, 10.0), max_bins=4, min_count=200.0) == (0.0, 1.0)  # too few: the full range
    assert fnf.equipopulated_edges(fine, np.zeros(10)) == (0.0, 1.0)
    peaked = np.zeros(10)
    peaked[9] = 1000.0  # every event in the last fine bin: no empty bin before it
    assert fnf.equipopulated_edges(fine, peaked) == (0.0, 1.0)


def test_the_fractions_follow_the_inclusive_measurement():
    """QCD = data - subtracted (negative bins 0, variances kept), each process over the sum; frac_<p>_up/down move the
    yield of p by its error and clip it at 0 (shapesmith Measure.fractions)."""
    data = fnf.Yields(np.array([100.0, 10.0]), np.array([100.0, 10.0]))
    subtract = [fnf.Yields(np.array([20.0, 15.0]), np.array([4.0, 9.0])), fnf.Yields(np.array([30.0, 1.0]), np.array([1.0, 1.0]))]
    ttbar = fnf.Yields(np.array([30.0, 1.0]), np.array([1.0, 1.0]))
    values = fnf.fraction_values(data, subtract, ttbar, None)
    assert set(values) == {"nominal", "frac_QCD_up", "frac_QCD_down", "frac_ttbar_J_up", "frac_ttbar_J_down"}
    qcd = np.array([50.0, 0.0])  # 100 - 20 - 30; 10 - 15 - 1 < 0 -> 0
    np.testing.assert_allclose(values["nominal"]["QCD"], qcd / (qcd + [30.0, 1.0]))
    np.testing.assert_allclose(values["nominal"]["ttbar"], [30.0 / 80.0, 1.0])
    qcd_error = np.sqrt([105.0, 20.0])  # the variances of data and the subtracted processes
    up = qcd + qcd_error
    np.testing.assert_allclose(values["frac_QCD_up"]["QCD"], up / (up + [30.0, 1.0]))
    down = np.maximum(0.0, qcd - qcd_error)
    np.testing.assert_allclose(values["frac_QCD_down"]["ttbar"], np.divide([30.0, 1.0], down + [30.0, 1.0]))
    with_w = fnf.fraction_values(data, subtract, ttbar, fnf.Yields(np.array([10.0, 0.0]), np.array([4.0, 0.0])))
    assert set(with_w["nominal"]) == {"QCD", "Wjets", "ttbar"} and {"frac_Wjets_up", "frac_Wjets_down"} <= set(with_w)
    np.testing.assert_allclose(sum(with_w["nominal"].values()), [1.0, 1.0])


# -- the payload -------------------------------------------------------------------------------------------------------


def _classes(inclusive, n=5):
    variations = [key[len(inclusive.correction["name"]):] for key in inclusive.syst_keys]
    result = []
    for k in range(n):
        edges = (0.0, 0.5, 1.0) if k % 2 else (0.0, 0.4, 0.7, 1.0)
        nbins = len(edges) - 1
        values = {v: {p: np.linspace(0.1 + k / 10, 0.2 + k / 10, nbins) + (0.01 if v != "nominal" else 0.0) * (i + 1)
                      for i, p in enumerate(inclusive.processes)} for v in variations}
        result.append(fnf.ClassFractions(edges, values))
    return result


@pytest.mark.parametrize("channel", ["mt", "tt"])
def test_the_model_correction_holds_the_inclusive_fractions_outside_the_gate(tmp_path, channel):
    correctionlib = pytest.importorskip("correctionlib")
    payload = write_payload(tmp_path / f"fake_factors_{channel}.json.gz", channel)
    suffixes = [s for _, s in fnf.legs(channel)]
    corrections, classes = [], {}
    for suffix in suffixes:
        inclusive = fnf.inclusive_fractions(payload, suffix)
        classes[suffix] = _classes(inclusive)
        corrections.append(fnf.model_correction(inclusive, "nn_a_", classes[suffix]))
    path = fnf.write(tmp_path / fnf.file_name("nn_a_", channel), fnf.correction_set(corrections, "test"))
    assert path.name == f"fractions_nn_a_{channel}.json.gz"
    model, reference = correctionlib.CorrectionSet.from_file(str(path)), correctionlib.CorrectionSet.from_file(str(payload))
    column = "mt_1" if channel != "tt" else "m_vis"
    for suffix in suffixes:
        name = f"process_fractions{suffix}"
        assert [i.name for i in model[name].inputs] == ["process", "nn_a_predicted_class", "nn_a_predicted_max_value", column, "n_jets", "syst"]
        for syst in ("nominal", "frac_ttbar_J_up"):
            key = f"{name}{syst}"
            for x, nj in ((10.0, 0.0), (50.0, 3.0), (90.0, 2.0)):
                for process in ("QCD", "ttbar"):
                    # class -1: the inclusive fractions, whatever the score
                    assert model[name].evaluate(process, -1.0, -1.0, x, nj, key) == reference[name].evaluate(process, x, nj, key)
                    for k, fractions in enumerate(classes[suffix]):
                        for score in (0.25, 0.45, 0.99):
                            index = min(int(np.searchsorted(fractions.edges, score, side="right")) - 1, len(fractions.edges) - 2)
                            assert model[name].evaluate(process, float(k), score, x, nj, key) == pytest.approx(fractions.values[syst][process][index], rel=1e-15, abs=0)  # correctionlib reads JSON to 1 ulp
            # an unknown key takes the nominal fractions, as the inclusive correction does
            assert model[name].evaluate("ttbar", 2.0, 0.9, 50.0, 1.0, "other") == model[name].evaluate("ttbar", 2.0, 0.9, 50.0, 1.0, f"{name}nominal")
        with pytest.raises(Exception):
            model[name].evaluate("ttbar", 5.0, 0.9, 50.0, 1.0, f"{name}nominal")  # no class 5


def test_invalid_model_corrections_are_reported(tmp_path):
    payload = write_payload(tmp_path / "fake_factors_mt.json.gz", "mt")
    inclusive = fnf.inclusive_fractions(payload, "")
    classes = _classes(inclusive)
    missing = fnf.ClassFractions(classes[0].edges, {"nominal": classes[0].values["nominal"]})
    with pytest.raises(AnalysisError, match="variations"):
        fnf.model_correction(inclusive, "nn_a_", [missing, *classes[1:]])
    no_ttbar = fnf.ClassFractions(classes[1].edges, {v: {"QCD": vals["QCD"]} for v, vals in classes[1].values.items()})
    with pytest.raises(AnalysisError, match="processes"):
        fnf.model_correction(inclusive, "nn_a_", [classes[0], no_ttbar, *classes[2:]])
    with pytest.raises(AnalysisError, match="no correction"):
        fnf.inclusive_fractions(payload, "_subleading")


@pytest.mark.parametrize("channel", ["et", "mt", "tt"])
def test_the_v7c_payload_has_the_structure_the_model_corrections_need(channel):
    path = V7C / "2018" / f"fake_factors_{channel}.json.gz"
    if not path.exists():
        pytest.skip(f"no CROWN payload {path}")
    for _, suffix in fnf.legs(channel):
        inclusive = fnf.inclusive_fractions(path, suffix)
        assert inclusive.split == "n_jets" and inclusive.binned == ("m_vis" if channel == "tt" else "mt_1")
        assert inclusive.processes == ["QCD", "ttbar"] and f"process_fractions{suffix}frac_ttbar_J_up" in inclusive.syst_keys
        fnf.model_correction(inclusive, "nn_a_", _classes(inclusive))


# -- the measurement from the run's histograms -------------------------------------------------------------------------


def test_the_script_measures_each_class_in_its_score_bins(tmp_path):
    correctionlib = pytest.importorskip("correctionlib")
    script = _script()
    payload = write_full_payload(tmp_path / "fake_factors_mt.json.gz", "mt")
    inclusive = fnf.inclusive_fractions(payload, "")
    fine = np.asarray(NN_FINE_BINNING)
    centres = 0.5 * (fine[:-1] + fine[1:])
    region, hset = "ff_fraction_ar", HistogramSet()
    rng = np.random.default_rng(3)
    shapes = {"data": 4.0, "EMB": 1.0, "ZL": 0.5, "TTJ": 1.0}
    for k in range(5):
        variable = fnf.score_variable("nn_a_", k)
        for process, scale in shapes.items():
            values = scale * np.where(centres > 0.2, 1.0 + centres * (k + 1), 0.0)
            hset[HistKey("mt", INCLUSIVE, process, region, NOMINAL_VARIATION, variable)] = Histogram(fine, values, values * (1.0 if process == "data" else 0.1))
    names = ("data", ("EMB", "ZL", "TTJ"), "TTJ", None)
    per_model, records = script.measure_leg(hset, "mt", "", region, names, ["nn_a_"], 5, inclusive)
    path = fnf.write(tmp_path / "fractions_nn_a_mt.json.gz", fnf.correction_set([per_model["nn_a_"]], "test"))
    model = correctionlib.CorrectionSet.from_file(str(path))["process_fractions"]
    for k, row in enumerate(records["nn_a_"]):
        assert len(row["edges"]) == 5  # 4 equipopulated bins: every class has thousands of events
        data, ttbar = np.array(row["data"]), np.array(row["ttbar_J"])
        qcd = data - ttbar * (1 + 1 + 0.5)  # data - (EMB + ZL + TTJ), each a multiple of the TTJ shape
        expected = ttbar / (qcd + ttbar)
        np.testing.assert_allclose(row["fractions"]["ttbar"], expected)
        for i in range(4):
            score = 0.5 * (row["edges"][i] + row["edges"][i + 1])
            assert model.evaluate("ttbar", float(k), score, 30.0, 1.0, "process_fractionsnominal") == pytest.approx(expected[i])
    del rng


# -- the run ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("switches, match", [
    ({"jet_fakes": "ff", "ff_nn_fractions": True}, "ff_nn_fractions requires nn_friend"),
    ({"jet_fakes": "mc", "nn_friend": True, "ff_nn_fractions": True}, "requires a fake-factor weight"),
    ({"jet_fakes": "ff", "nn_friend": True, "ff_fraction_regions": True}, "ff_fraction_regions requires jet_fakes: mc"),
    ({"jet_fakes": "mc", "ff_fraction_regions": True}, "ff_fraction_regions requires jet_fakes: mc and nn_friend"),
    ({"jet_fakes": "mc", "nn_friend": True, "ff_fraction_payload": "x"}, "ff_fraction_payload requires ff_fraction_regions"),
])
def test_invalid_fraction_switches_are_reported(switches, match):
    with pytest.raises(AnalysisError, match=match):
        parse(TauSwitches, {"sample_lists": ["sm2018_binned_v3"], "fit_categories": "none", **switches})


def test_the_jet_fakes_read_the_fake_factors_of_the_model():
    on = ff_run(ff_nn_fractions=True, nn_prefix=PREFIXES[0], nn_friend_prefixes=PREFIXES, study_uncertainties=True)
    off = ff_run(nn_prefix=PREFIXES[0], nn_friend_prefixes=PREFIXES, study_uncertainties=True)
    mt, reference = build(on).channel("mt"), build(off).channel("mt")
    assert mt.region("anti_iso").add_weights == {"fake_factor": f"{PREFIXES[0]}fake_factor"}
    assert reference.region("anti_iso").add_weights == {"fake_factor": "fake_factor"}
    switches = parse(TauSwitches, on.switches)
    assert switches.ff_prefix == PREFIXES[0] and parse(TauSwitches, off.switches).ff_prefix == ""
    assert {f"{PREFIXES[0]}fake_factor", f"{PREFIXES[0]}fake_factor_raw"} <= set(friend_columns("mt", switches))
    assert "fake_factor" not in friend_columns("mt", switches)
    dm = [v for v in mt.variations if v.name.startswith("CMS_ff_dm_nonclosure_mt")]
    assert dm and all(set(v.derived) == {f"{PREFIXES[0]}fake_factor"} for v in dm)
    assert fake_factor_weight("tt", "raw", "p_") == "0.5 * p_fake_factor_1_raw * (id_tau_vsJet_Medium_1 < 0.5) + 0.5 * p_fake_factor_2_raw * (id_tau_vsJet_Medium_2 < 0.5)"


def test_the_skims_keep_the_fake_factors_of_every_model():
    """With ff_nn_fractions one skim serves the runs of every model of the friend and one with the inclusive fake
    factors: it keeps all their columns (their shifts are read where the friend has them)."""
    on, off = (build(ff_run(("mt", "tt"), ff_nn_fractions=fractions, nn_prefix=PREFIXES[0], nn_friend_prefixes=PREFIXES)) for fractions in (True, False))
    for prefix in ("", *PREFIXES):
        assert {f"{prefix}fake_factor", f"{prefix}fake_factor_raw"} <= set(on.channel("mt").keep_columns)
        assert {f"{prefix}fake_factor_{leg}{raw}" for leg in (1, 2) for raw in ("", "_raw")} <= set(on.channel("tt").keep_columns)
    assert "fake_factor_1" not in on.channel("mt").keep_columns and "fake_factor" not in on.channel("tt").keep_columns
    assert not any("fake_factor" in c for name in ("mt", "tt") for c in off.channel(name).keep_columns)  # the run's own only


def test_the_fraction_regions_and_variables(tmp_path):
    for channel in ("mt", "tt"):
        write_payload(tmp_path / f"fake_factors_{channel}.json.gz", channel)
    run = build(fraction_run(ff_fraction_payload=str(tmp_path / "fake_factors_{channel}.json.gz")))
    mt, tt = run.channel("mt"), run.channel("tt")
    # the fraction regions of the inclusive measurement (tt_fraction_region application), unweighted
    for channel, names in (("mt", {"": "ff_fraction_ar"}), ("tt", {"": "ff_fraction_ar_1", "_subleading": "ff_fraction_ar_2"})):
        for suffix, name in names.items():
            leg = 2 if channel == "mt" else (1 if suffix == "" else 2)
            measured = ff_measurement.leg_regions(channel, "2018", leg, suffix, "application")[f"process_fractions{suffix}_ar"]
            region = run.channel(channel).region(name)
            assert region.replace_cuts == measured and region.add_weights == {} and region.replace_weights == {}
    for prefix in PREFIXES:
        for k in range(5):
            variable = mt.variables[fnf.score_variable(prefix, k)]
            assert variable.expr == f"{prefix}predicted_max_value - 1000.0 * ({prefix}predicted_class != {k})" and len(variable.edges) == 1001
    assert tuple(mt.variables["FFfrac_incl_0"].edges) == (0.0, 30.0, 70.0) and tuple(mt.variables["FFfrac_incl_1"].edges) == (0.0, 40.0, 55.0, 70.0)
    assert mt.variables["FFfrac_incl_1"].expr == "mt_1 - 1000.0 * (~((n_jets >= 2.5) & (n_jets < 22.5)))"
    assert "FFfrac_incl_subleading_0" in tt.variables and "FFfrac_incl_subleading_0" not in mt.variables
    plain = build(fraction_run()).channel("mt")  # without the payload: no check variables
    assert not any(name.startswith("FFfrac_incl") for name in plain.variables)
    # the fraction variables replace the control variables (the run reads the input-validation skims, which lack them)
    assert {name for name in plain.variables if not name.startswith("FFfrac_")} == {"yield"}
