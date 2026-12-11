"""The run YAMLs of the shift production v8 (v8 spec SH21): smrun2_binned_v8_ff_nn and its fake-factor variant with
W+jets smrun2_binned_v8_ff_w_nn. Each is the NN run of v7b it copies on the production smrun2_binned_v8: one n-tuple base
for every kind, the friends fastmtt, ff_v8 (ff_v8_w) and nn_v8 of that tag, the models M3 and AB_NV1 of nn_v8 with the
fake factors of their NN categories (V37, ff_nn_fractions), the systematics stage S1 in the YAML, and skims and outputs
of its own. The overrides of the YAML header give AB_NV1 (the same skims) and the S0 cards (skims of their own)."""
import re
from pathlib import Path

import pytest
from shapesmith.config import FriendConfig, load_analysis
from shapesmith.model import ColumnVariation, declared_only
from shapesmith.skim import needed_columns, read_variations, required_shifted

from bbtautau_shapesmith.constants import TAU_CHANNELS
from tests.helpers import ERAS, REPO
from tests.test_nn_runs import dump, load

STORE = "/store/user/sdaigler/CROWN/ntuples/smrun2_binned_v8"
CEPH = Path("/ceph/sdaigler/shapesmith/smrun2_binned_v8")
V8_RUNS = {  # run YAML -> (fake-factor friend, the v7b run it copies, its skims)
    "smrun2_binned_v8_ff_nn": ("ff_v8", "smrun2_binned_v7b_ff_nn_m0_v1", "tau_ff_nn"),
    "smrun2_binned_v8_ff_w_nn": ("ff_v8_w", "smrun2_binned_v7b_ff_w_nn_m0_v1", "tau_ff_w_nn"),
}
MODELS = ["nn_m3abnv1_", "nn_m0k4abnv1_"]  # M3 and AB_NV1, the MODELS of CROWN sm_nn_classifier
S1 = {"shift_set": "v8", "crown_shifts": True, "signal_theory": ["qcd_scale", "parton_shower", "pdf"], "ttbar_parton_shower": True, "ttbar_shape": True, "heavy_flavour": True}
RUNS = [(name, era) for name in V8_RUNS for era in ERAS]


def header_overrides(name: str, first: str) -> list[str]:
    """The -s overrides of a command block of the YAML header: from the line whose first override is `first` to the
    last line of the block that continues with a backslash."""
    lines = [line.lstrip("# ") for line in (REPO / "configs" / f"{name}.yaml").read_text().splitlines()]
    start = next(i for i, line in enumerate(lines) if re.match(rf'-s "?{re.escape(first)}', line))
    block = []
    for line in lines[start:]:
        block.append(line)
        if not line.rstrip().endswith("\\"):
            break
    return [value.strip('"') for value in re.findall(r'-s ("[^"]+"|\S+)', " ".join(block))]


@pytest.mark.parametrize("name,era", RUNS)
def test_each_v8_run_is_its_v7b_nn_run_on_the_v8_production(name, era):
    ff, copied, skims = V8_RUNS[name]
    v8, v7b = load(name, era), load(copied, era)
    assert v8.ntuples.base == f"{STORE}/CROWNRun" and not v8.ntuples.bases
    assert v8.ntuples.friends == [  # the data FF friends of P7-P9 lack the FF shifts (--shifts None): own tag, produced again
        FriendConfig(base=f"{STORE}/CROWNFriend/fastmtt", channels=TAU_CHANNELS),
        FriendConfig(base=f"{STORE}/CROWNFriend/{ff}", applies_to=("mc", "embedding"), channels=TAU_CHANNELS),
        FriendConfig(base=f"{STORE}/CROWNFriend/{ff}_data", applies_to=("data",), channels=TAU_CHANNELS),
        FriendConfig(base=f"{STORE}/CROWNFriend/nn_v8", channels=TAU_CHANNELS),
    ]
    expected, actual = dump(v7b), dump(v8)
    expected["switches"].update(nn_prefix=MODELS[0], nn_friend_prefixes=MODELS, ff_nn_fractions=True, **S1)
    expected["ntuples"], expected["workers"] = actual["ntuples"], actual["workers"]
    assert actual == expected
    assert (v8.skim_dir, v8.output_dir) == (CEPH / "skims" / skims / era, CEPH / "output" / f"{skims}_m3" / era)
    assert v8.workers <= 3  # portal2: 180 GB for the skims with every shift (SH24)


@pytest.mark.parametrize("name", V8_RUNS)
def test_the_runs_of_both_models_share_the_skims(name):
    """AB_NV1 (-s switches.nn_prefix=nn_m0k4abnv1_ of the header) needs the columns of the M3 skims and, under every
    shift, only shifted columns the M3 skim reads: the stored skims serve it."""
    assert header_overrides("smrun2_binned_v8_ff_nn", f"switches.nn_prefix={MODELS[1]}")[1].startswith("output_dir=")
    m3 = load_analysis(load(name, "2018"))
    ab = load_analysis(load(name, "2018", f"switches.nn_prefix={MODELS[1]}"))
    for channel_name in (*TAU_CHANNELS, "em"):
        mine, other = m3.channel(channel_name), ab.channel(channel_name)
        for sample in mine.samples:
            columns = needed_columns(mine, sample)
            assert needed_columns(other, sample) == columns, sample.nick
            read = columns | {c + v.suffix for v in read_variations(mine, sample) if v.suffix for c in columns}
            assert {c for cs in required_shifted(other, sample).values() for c in cs} <= read, sample.nick


@pytest.mark.parametrize("era", ERAS)
def test_the_s1_run_fills_the_v8_shifts(era):
    analysis = load_analysis(load("smrun2_binned_v8_ff_nn", era))
    varied = {v.name for channel in analysis.channels.values() for v in channel.variations if not (isinstance(v, ColumnVariation) and declared_only(v))}
    assert {f"CMS_res_j_{era}Up", "CMS_htt_ttbarShapeUp", "CMS_htt_heavy_flavourUp", "ps_isr_ttbarUp"} <= {name.split("%")[0] for name in varied}
    assert any(name.startswith("CMS_scale_t_dm0_") for name in varied) and any(name.startswith("CMS_eff_t_highpT_") for name in varied)
    for channel_name in TAU_CHANNELS:  # the jet fakes weighted with the fake factors of M3
        weight = analysis.channel(channel_name).region("anti_iso").add_weights["fake_factor"]
        assert re.findall(r"\w*fake_factor\w*", weight) and all(c.startswith(MODELS[0]) for c in re.findall(r"\w*fake_factor\w*", weight))


@pytest.mark.parametrize("era", ERAS)
def test_the_s0_overrides_give_the_nominal_only_run(era):
    """The S0 cards of the header: every CROWN shift declared only, the inclusive fake factors, skims of their own."""
    overrides = header_overrides("smrun2_binned_v8_ff_nn", "switches.crown_shifts=false")
    config = load("smrun2_binned_v8_ff_nn", era, *overrides)
    assert (config.skim_dir, config.output_dir) == (CEPH / "skims" / "tau_ff_nn_s0" / era, CEPH / "output" / "tau_ff_nn_m3_s0" / era)
    analysis = load_analysis(config)
    for channel in analysis.channels.values():
        crown = [v for v in channel.variations if isinstance(v, ColumnVariation) and v.suffix and v.suffix.startswith("__CMS_") and "ff_" not in v.suffix.lower()]
        assert crown and all(declared_only(v) for v in crown if not v.name.startswith("CMS_ff"))
    for channel_name in TAU_CHANNELS:  # the inclusive fake factors, as in v7b
        weight = analysis.channel(channel_name).region("anti_iso").add_weights["fake_factor"]
        assert re.findall(r"\w*fake_factor\w*", weight) and all(c.startswith("fake_factor") for c in re.findall(r"\w*fake_factor\w*", weight))
