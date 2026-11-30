"""veet_tof_bands.load_recording and the veet_tof_gate.py command."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import veet_tof_bands as tb  # noqa: E402
import veet_tof_gate as gate  # noqa: E402

T0_MS = 1785173994000


def _tof_row(t_ms, conf1, conf2, dist1, dist2):
    vals = [conf1, conf2, dist1, dist2]
    cells = ["" if v is None else f"{v:g}" for v in vals for _ in range(64)]
    return ",".join([str(t_ms), "TOF"] + cells)


def _write_device(folder: Path, rows, inf=True) -> Path:
    folder.mkdir()
    lines = []
    if inf:
        lines.append(f"{T0_MS},INF,x,SN123,FW9,2000,2000,2000,2000,end")
    lines.append(f"{T0_MS},ALS,1,2,3")  # other sensors are ignored
    lines += rows
    (folder / "ABC_Sensor_Data.csv").write_text("\n".join(lines) + "\n")
    return folder


def test_load_recording_sorts_and_reads_metadata(tmp_path):
    rows = [_tof_row(T0_MS + 2000, 200, 0, 300, 0),   # out of order on purpose
            _tof_row(T0_MS, 100, 0, 600, 0)]
    rec = tb.load_recording(_write_device(tmp_path / "dev", rows))
    assert rec.z1_mm.shape == (2, 8, 8)
    assert np.allclose(rec.times_utc_s, [T0_MS / 1000, T0_MS / 1000 + 2])   # ms detected
    assert (rec.z1_mm[0] == 600).all() and (rec.conf1_raw[1] == 200).all()
    assert rec.sample_period_s == 2.0
    assert (rec.serial_number, rec.firmware, rec.source) == ("SN123", "FW9", "ABC_Sensor_Data.csv")
    assert rec.z2_mm is not None


def test_load_recording_single_return_and_no_inf(tmp_path):
    rows = [_tof_row(T0_MS + 5000 * i, 100, None, 600, None) for i in range(3)]
    rec = tb.load_recording(_write_device(tmp_path / "dev", rows, inf=False))
    assert rec.z2_mm is None and rec.conf2_raw is None
    assert rec.sample_period_s == 5.0                       # from timestamps
    # the file itself is accepted as well as its folder
    assert tb.load_recording(tmp_path / "dev" / "ABC_Sensor_Data.csv").z1_mm.shape == (3, 8, 8)


def test_gate_command_writes_outputs(tmp_path):
    # 600 mm at confidence 255 passes the curve everywhere; zero distance = far.
    rows = [_tof_row(T0_MS + 2000 * i, 255, 0, 600, 0) for i in range(5)]
    rows += [_tof_row(T0_MS + 2000 * i, 0, 0, 0, 0) for i in range(5, 10)]
    dev = _write_device(tmp_path / "dev", rows)
    assert gate.main([str(dev)]) == 0
    out = dev / gate.OUT_SUBDIR

    summary = (out / "summary.txt").read_text()
    assert f"Gate version:      {tb.CONFIDENCE_GATE_VERSION}" in summary
    assert f"k = {tb.CONFIDENCE_FIT.k:.3f}" in summary
    assert "Zone-time kept:                   100.0%" in summary

    bands = {r["band"]: r for r in csv.DictReader(open(out / "bands.csv"))}
    assert float(bands["intermediate"]["pct_of_valid"]) == 50.0
    assert float(bands["far"]["pct_of_valid"]) == 50.0

    frames = list(csv.DictReader(open(out / "per_frame.csv")))
    assert len(frames) == 10 and frames[0]["valid_zones"] == "48"
    assert frames[0]["nearest_mm"] == "600" and frames[-1]["median_D"] == "0.500"

    hist = list(csv.DictReader(open(out / "dioptric_histogram.csv")))
    assert abs(sum(float(r["valid_zone_hours"]) for r in hist) - 10 * 48 * 2 / 3600) < 1e-3

    npz = np.load(out / "gated_arrays.npz")
    meta = json.loads(str(npz["meta_json"]))
    assert npz["valid"].shape == (10, 8, 8) and meta["gate_version"] == tb.CONFIDENCE_GATE_VERSION


def test_gate_command_reports_missing_recording(tmp_path, capsys):
    assert gate.main([str(tmp_path / "missing")]) == 1
    assert "does not exist" in capsys.readouterr().err


def _scene():
    """One frame: wall at 1000 mm, a 2x2 page at 300 mm, one isolated stray zone at
    200 mm, a 50 mm occluder, and a 150 mm zone in the excluded top row."""
    z = np.full((1, 8, 8), 1000.0)
    z[0, 3:5, 3:5] = 300.0          # page (rows/cols 4-5): inside the central 4x4
    z[0, 6, 0] = 200.0              # isolated stray return, no neighbour agrees
    z[0, 6, 7] = 50.0               # occluder: ignored
    z[0, 0, 4] = 150.0              # top row: outside the analysis field
    return z


def test_frame_summaries_definitions():
    z = _scene()
    fs = tb.frame_summaries(z, np.ones(z.shape, dtype=bool))
    assert fs["nearest"][0] == 200.0                 # the stray zone
    assert fs["nearest_confirmed"][0] == 300.0       # needs a neighbour within 15%
    assert fs["central_median"][0] == 1000.0         # 4 page zones of 16
    assert fs["field_median"][0] == 1000.0
    assert fs["occluded_zones"][0] == 1 and fs["viewing_zones"][0] == 47
    assert np.isclose(fs["near_fraction"][0], 5 / 47)  # page + stray
    assert np.isclose(fs["field_median_D"][0], 1.0)


def test_frame_summaries_respect_the_gate_and_empty_frames():
    z = _scene()
    acc = np.ones(z.shape, dtype=bool)
    acc[0, 6, 0] = False                             # the gate rejected the stray zone
    fs = tb.frame_summaries(z, acc)
    assert fs["nearest"][0] == 300.0
    none = tb.frame_summaries(z, np.zeros(z.shape, dtype=bool))
    assert np.isnan(none["nearest"][0]) and np.isnan(none["near_fraction"][0])
    assert none["viewing_zones"][0] == 0


def test_per_frame_csv_has_named_summaries(tmp_path):
    rows = [_tof_row(T0_MS + 2000 * i, 255, 0, 600, 0) for i in range(3)]
    dev = _write_device(tmp_path / "dev", rows)
    assert gate.main([str(dev)]) == 0
    frames = list(csv.DictReader(open(dev / gate.OUT_SUBDIR / "per_frame.csv")))
    for col in ("nearest_confirmed_mm", "central_median_mm", "central_median_D", "near_fraction"):
        assert col in frames[0]
    assert frames[0]["nearest_confirmed_mm"] == "600" and frames[0]["near_fraction"] == "0.000"
    assert "nearest_confirmed" in (dev / gate.OUT_SUBDIR / "summary.txt").read_text()
