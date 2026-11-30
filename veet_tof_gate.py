"""veet_tof_gate.py -- apply the VEET TOF confidence gate to recordings.

Usage
-----
    python veet_tof_gate.py <recording> [<recording> ...]

<recording> is a VEET device folder (the folder containing a file ending in
Sensor_Data.csv) or that file itself. For each recording, results are written
to a "tof_gated" folder next to the data:

    summary.txt              gate parameters to quote, and the headline results
    bands.csv                valid zone-time in each reporting band
    dioptric_histogram.csv   valid zone-time in 0.25 D bins
    per_frame.csv            one row per sample
    gated_arrays.npz         the resolved per-zone distances and masks

Options
-------
    --out DIR          write results to DIR/<recording name>/ instead
    --thresholds FILE  use a different thresholds JSON (default: the
                       veet_tof_confidence_thresholds.json next to this script)

Needs Python 3.10+ and numpy. All gating is done by veet_tof_bands.py, which
must sit in the same folder as this script, together with the thresholds JSON.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
import veet_tof_bands as tb  # noqa: E402

TOOL_VERSION = "1.0"
OUT_SUBDIR = "tof_gated"


def _iso(t: float) -> str:
    if not np.isfinite(t):
        return ""
    return datetime.fromtimestamp(float(t), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt(v: float, nd: int) -> str:
    return "" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def _sha12(path: "str | Path") -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def gate_recording(rec: tb.Recording) -> dict:
    """Resolve both returns, gate, and restrict to the 48-zone analysis field."""
    if rec.z2_mm is not None:
        z, conf, amb = tb.resolve_dual_return(rec.z1_mm, rec.conf1_raw, rec.z2_mm, rec.conf2_raw)
    else:  # single-return file: no Object 2 to resolve against
        z, conf = np.asarray(rec.z1_mm, float), np.asarray(rec.conf1_raw, float)
        amb = np.zeros(z.shape, dtype=bool)
    valid = tb.analysis_mask(z, conf)
    return {"z": z, "conf": conf, "valid": valid, "ambiguous": amb & tb.ANALYSIS_FIELD,
            "diopters": tb.to_diopters(z)}


def summarise(rec: tb.Recording, g: dict) -> dict:
    dt = rec.sample_period_s
    field = tb.ANALYSIS_FIELD
    valid, amb, D = g["valid"], g["ambiguous"], g["diopters"]
    n_field = valid[..., field].size
    d_valid = D[valid]
    bidx = tb.band_index(g["z"])[valid]
    band_s = np.array([(bidx == b.index).sum() * dt for b in tb.BANDS], dtype=float)
    hist_s = tb.dioptric_histogram(g["z"], g["conf"], dt)
    return {
        "n_frames": int(valid.shape[0]),
        "kept_frac": float(valid.sum()) / n_field if n_field else float("nan"),
        "ambiguous_frac": float(amb.sum()) / n_field if n_field else float("nan"),
        "valid_zone_hours": float(valid.sum()) * dt / 3600.0,
        "frames_any_valid": float(valid.any(axis=(-2, -1)).mean()) if valid.size else float("nan"),
        "median_D": float(np.median(d_valid)) if d_valid.size else float("nan"),
        "mean_D": float(np.mean(d_valid)) if d_valid.size else float("nan"),
        "band_s": band_s,
        "hist_s": hist_s,
    }


def write_summary(path: Path, rec: tb.Recording, s: dict, thresholds: Path, fs: dict) -> None:
    dt = rec.sample_period_s
    t = rec.times_utc_s[np.isfinite(rec.times_utc_s)]
    fit = tb.CONFIDENCE_FIT
    valid_s = s["band_s"].sum()
    L = []
    L.append("VEET TOF confidence gating: summary")
    L.append(f"Written {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by veet_tof_gate.py {TOOL_VERSION}")
    L.append("")
    L.append("RECORDING")
    L.append(f"  File:              {rec.source}")
    L.append(f"  Device serial:     {rec.serial_number or '(not recorded)'}")
    L.append(f"  Firmware:          {rec.firmware or '(not recorded)'}")
    if t.size:
        L.append(f"  First sample:      {_iso(t[0])}")
        L.append(f"  Last sample:       {_iso(t[-1])}")
    L.append(f"  Samples:           {s['n_frames']} at {dt:g} s ({s['n_frames'] * dt / 3600:.2f} h)")
    L.append("  Returns:           " + ("Object 1 and Object 2 (dual-return resolution applied)"
                                       if rec.z2_mm is not None else
                                       "Object 1 only (no Object 2 in file; dual-return resolution skipped)"))
    L.append("")
    L.append("GATE (quote these with any results)")
    L.append(f"  Gate version:      {tb.CONFIDENCE_GATE_VERSION}")
    if fit is not None:
        L.append("  Curve:             min_raw(d) = clip(ceil(a * d^-k), floor, 255), d in mm")
        L.append(f"  a = {fit.a:.4g}   k = {fit.k:.3f}   floor = {fit.floor_min_raw}   "
                 f"({fit.n_anchors_fit} bench anchors)")
    else:
        L.append(f"  Curve:             {tb.CONFIDENCE_CURVE_DESCRIPTION}")
    if tb.WEAK_UNBACKED_EXCLUDE_BELOW_MM > 0:
        L.append(f"  Weak returns with nothing behind them nearer than "
                 f"{tb.WEAK_UNBACKED_EXCLUDE_BELOW_MM:g} mm are excluded")
    L.append(f"  Thresholds file:   {thresholds.name} (sha256 {_sha12(thresholds)})")
    L.append(f"  Analysis field:    {int(tb.ANALYSIS_FIELD.sum())} zones (top and bottom rows dropped)")
    L.append("")
    L.append("RESULTS (analysis field, all samples; no wear-time filtering applied)")
    L.append(f"  Zone-time kept:                   {100 * s['kept_frac']:.1f}%")
    L.append(f"  Zone-time excluded as ambiguous:  {100 * s['ambiguous_frac']:.1f}%")
    L.append(f"  Valid zone-hours:                 {s['valid_zone_hours']:.1f}")
    L.append(f"  Samples with any valid zone:      {100 * s['frames_any_valid']:.1f}%")
    L.append(f"  Median vergence of valid time:    {_fmt(s['median_D'], 2)} D")
    L.append(f"  Mean vergence of valid time:      {_fmt(s['mean_D'], 2)} D")
    L.append("")
    L.append("SHARE OF VALID ZONE-TIME BY REPORTING BAND")
    for b, sec in zip(tb.BANDS, s["band_s"]):
        pct = 100 * sec / valid_s if valid_s else float("nan")
        L.append(f"  {_band_range_cm(b):>12}  {b.name:<20} {_fmt(pct, 1):>6}%")
    L.append("")
    L.append("Far (>= 2 m) includes zones with no return, which are treated as optical infinity.")
    L.append("0-10 cm is something touching or covering the sensor, not a viewing distance. It is")
    L.append("included above to match the white paper, but left out of the per-frame summaries.")
    L.append("")
    L.append("PER-FRAME SUMMARIES (white paper section 3.5; one value per sample, in per_frame.csv)")
    L.append("Share of all samples, and hours, with the summary nearer than 40 cm and 20 cm.")
    L.append("Report results by summary name: on the same data they differ several-fold.")
    n = len(fs["nearest"])
    for name in ("nearest", "nearest_confirmed", "central_median", "field_median"):
        v = np.nan_to_num(fs[name], nan=np.inf)
        p40, p20 = float(np.mean(v < 400)), float(np.mean(v < 200))
        L.append(f"  {name:<18}  < 40 cm: {100 * p40:5.1f}% ({p40 * n * dt / 3600:.2f} h)"
                 f"   < 20 cm: {100 * p20:5.1f}% ({p20 * n * dt / 3600:.2f} h)")
    nf = fs["near_fraction"]
    L.append(f"  {'near_fraction':<18}  mean {_fmt(100 * float(np.nanmean(nf)) if np.isfinite(nf).any() else float('nan'), 1)}%"
             " of viewing zones nearer than 40 cm")
    L.append("Near-work episodes (minimum duration, tolerated gaps) are not defined by this method;")
    L.append("state the rule you use.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def _band_range_cm(b: tb.Band) -> str:
    hi = "" if np.isinf(b.z_max_mm) else f"{b.z_max_mm / 10:g}"
    return f">= {b.z_min_mm / 10:g} cm" if not hi else f"{b.z_min_mm / 10:g}-{hi} cm"


def write_bands_csv(path: Path, s: dict) -> None:
    total = s["band_s"].sum()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["band", "from_mm", "to_mm", "from_D", "to_D", "valid_zone_hours", "pct_of_valid"])
        for b, sec in zip(tb.BANDS, s["band_s"]):
            w.writerow([b.name, f"{b.z_min_mm:g}", "" if np.isinf(b.z_max_mm) else f"{b.z_max_mm:g}",
                        "" if np.isinf(b.d_max) else f"{b.d_max:.2f}", f"{b.d_min:.2f}",
                        f"{sec / 3600:.4f}", _fmt(100 * sec / total if total else float("nan"), 2)])


def write_histogram_csv(path: Path, s: dict) -> None:
    edges = tb.D_BIN_EDGES
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["from_D", "to_D", "valid_zone_hours"])
        for i, sec in enumerate(s["hist_s"]):
            hi = f"{edges[i + 1]:.2f}" if i + 1 < len(edges) else ""
            w.writerow([f"{edges[i]:.2f}", hi, f"{sec / 3600:.4f}"])


def _vergence(mm: np.ndarray) -> np.ndarray:
    """Distance -> diopters for per-frame summaries; NaN stays NaN."""
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(mm), tb.to_diopters(np.nan_to_num(mm, nan=tb.NO_RETURN_SENTINEL_MM)), np.nan)


def write_per_frame_csv(path: Path, rec: tb.Recording, g: dict, fs: dict) -> None:
    n_valid = g["valid"].sum(axis=(-2, -1))
    n_amb = g["ambiguous"].sum(axis=(-2, -1))
    # Column order: the original columns first (unchanged), new summaries appended.
    # (column name, distance mm, vergence D). Medians use the median of the zones' own
    # vergences; for the nearest summaries 1000 / distance is exact.
    cols = [("median", fs["field_median"], fs["field_median_D"]),
            ("nearest", fs["nearest"], _vergence(fs["nearest"])),
            ("nearest_confirmed", fs["nearest_confirmed"], _vergence(fs["nearest_confirmed"])),
            ("central_median", fs["central_median"], fs["central_median_D"])]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["time_utc", "time_utc_s", "valid_zones", "occluded_zones", "ambiguous_zones"]
        for name, _, _ in cols:
            header += [f"{name}_mm", f"{name}_D"]
        w.writerow(header + ["near_fraction"])
        for i in range(n_valid.shape[0]):
            t = rec.times_utc_s[i]
            row = [_iso(t), _fmt(t, 3), int(n_valid[i]), int(fs["occluded_zones"][i]), int(n_amb[i])]
            for _, mm, d in cols:
                row += [_fmt(mm[i], 0), _fmt(d[i], 3)]
            w.writerow(row + [_fmt(fs["near_fraction"][i], 3)])


def write_arrays(path: Path, rec: tb.Recording, g: dict, thresholds: Path) -> None:
    fit = tb.CONFIDENCE_FIT
    meta = {"tool": f"veet_tof_gate.py {TOOL_VERSION}", "source": rec.source,
            "serial_number": rec.serial_number, "firmware": rec.firmware,
            "sample_period_s": rec.sample_period_s, "gate_version": tb.CONFIDENCE_GATE_VERSION,
            "curve_a": fit.a if fit else None, "curve_k": fit.k if fit else None,
            "thresholds_file": thresholds.name, "thresholds_sha256_12": _sha12(thresholds),
            "no_return_coded_as_mm": tb.NO_RETURN_SENTINEL_MM}
    np.savez_compressed(path, times_utc_s=rec.times_utc_s, z_mm=g["z"].astype(np.float32),
                        valid=g["valid"], ambiguous=g["ambiguous"], analysis_field=tb.ANALYSIS_FIELD,
                        meta_json=np.array(json.dumps(meta)))


def process(path: str, out_root: "str | None", thresholds: Path) -> Path:
    rec = tb.load_recording(path)
    src = Path(path).resolve()
    name = src.name if src.is_dir() else src.parent.name
    if out_root:
        out = Path(out_root) / name
    else:
        out = (src if src.is_dir() else src.parent) / OUT_SUBDIR
    out.mkdir(parents=True, exist_ok=True)

    g = gate_recording(rec)
    s = summarise(rec, g)
    fs = tb.frame_summaries(g["z"], g["valid"])
    write_summary(out / "summary.txt", rec, s, thresholds, fs)
    write_bands_csv(out / "bands.csv", s)
    write_histogram_csv(out / "dioptric_histogram.csv", s)
    write_per_frame_csv(out / "per_frame.csv", rec, g, fs)
    write_arrays(out / "gated_arrays.npz", rec, g, thresholds)
    return out


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply the VEET TOF confidence gate to one or more recordings.",
        epilog="Example: python veet_tof_gate.py \"D:\\VEET\\25060544-4\"")
    parser.add_argument("recordings", nargs="+",
                        help="VEET device folder(s), or *Sensor_Data.csv file(s)")
    parser.add_argument("--out", default=None, help="Write results under this folder instead")
    parser.add_argument("--thresholds", default=None, help="Alternative thresholds JSON")
    args = parser.parse_args(argv)

    thresholds = Path(args.thresholds).resolve() if args.thresholds else Path(tb.CONFIDENCE_THRESHOLDS_PATH)
    if not thresholds.exists():
        print(f"Thresholds file not found: {thresholds}\n"
              "Keep veet_tof_confidence_thresholds.json in the same folder as this script.", file=sys.stderr)
        return 1
    tb.reload_confidence_thresholds(thresholds)
    fit = tb.CONFIDENCE_FIT
    print(f"Gate v{tb.CONFIDENCE_GATE_VERSION}" + (f": a = {fit.a:.4g}, k = {fit.k:.3f}" if fit else ""))

    failed = 0
    for path in args.recordings:
        try:
            out = process(path, args.out, thresholds)
        except (FileNotFoundError, ValueError) as e:
            print(f"  {path}: {e}", file=sys.stderr)
            failed += 1
            continue
        print(f"  {path}\n    -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
