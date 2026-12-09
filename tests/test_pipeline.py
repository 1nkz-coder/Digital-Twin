"""Level 1–3 checks of the test ladder: physics, leakage and fault signatures."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pvt_twin import config as C, data, physics, faults, features, seq_models  # noqa: E402


@pytest.fixture(scope="module")
def frame():
    p = C.PROCESSED / "modelling_frame.csv"
    d = pd.read_csv(p, parse_dates=["ts"]) if p.exists() else data.build()
    d["date"] = pd.to_datetime(d["date"]).dt.date
    return d


def test_stc_matches_datasheet():
    pv = physics.sdm("pv", np.array([1000.0]), np.array([25.0]))
    assert abs(pv["P"][0] - 270) < 0.5 and abs(pv["V"][0] - 31.4) < 0.1 and abs(pv["I"][0] - 8.6) < 0.05
    pvt = physics.sdm("pvt", np.array([1000.0]), np.array([25.0]))
    assert abs(pvt["P"][0] - 200) < 2.0 and abs(pvt["Voc"][0] - 46.43) < 0.05


def test_split_is_disjoint_and_covers_every_month(frame):
    by = frame.groupby("date")["split"].nunique()
    assert (by == 1).all()                                  # no day in two sets
    months = frame.assign(m=frame.ts.dt.month).groupby("split")["m"].nunique()
    assert (months == 10).all()                             # March–December in every set
    assert set(frame.split) == {"train", "val", "test"}


def test_windows_stay_inside_blocks(frame):
    te = frame[frame.split == "test"].reset_index(drop=True)
    X, idx = seq_models.windows(te, ["G"], C.WINDOW)
    blk = te.block.values
    assert (blk[idx] == blk[idx - (C.WINDOW - 1)]).all()


def test_bypass_short_cuts_voltage_by_a_third(frame):
    te = frame[frame.split == "test"].reset_index(drop=True)
    rng = np.random.default_rng(0)
    s = te.index[(te.G > 600)][0]
    ep = faults.Episode(3, int(te.block[s]), int(s), int(s) + 8, "pv", {})
    out = faults.inject(te, [ep], rng, noise=dict(I=0, P=0, V=0))
    ratio = out.pv_V.values[s:s + 8] / te.pv_V.values[s:s + 8]
    assert np.allclose(ratio[te.G.values[s:s + 8] > 50], 2 / 3, atol=0.01)


def test_clean_stream_has_no_labels(frame):
    te = frame[frame.split == "test"]
    assert (faults.clean_stream(te, 0).label == 0).all()


def test_pump_failure_raises_pvt_temperature(frame):
    te = frame[frame.split == "test"].reset_index(drop=True)
    s = int(te.index[(te.G > 600)][0])
    ep = faults.Episode(6, int(te.block[s]), s, s + 12, "pvt", {})
    out = faults.inject(te, [ep], np.random.default_rng(0), noise=dict(I=0, P=0, V=0))
    assert out.T2.values[s + 11] > te.T2.values[s + 11]
