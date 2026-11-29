"""Build the VEET TOF gating zip(s) for distribution.

    python release/build_tof_release.py --paper <white paper PDF> [--example <device folder>]
    python release/build_tof_release.py --advanced

The standard package is what goes to VEET users: the white paper, the gate
command, the gating module and the curve. The advanced package (gate
comparison and bench tools) is sent on request; it is self-contained and also
includes the standard command.

Code files are taken from the last commit (git HEAD), so every zip matches a
commit recorded in its VERSION.txt. The build stops if any of them has
uncommitted changes, unless --allow-dirty is given (VERSION.txt then says so).

--example copies the recording's *Sensor_Data.csv into example/ and runs the
packaged command on it to produce example/expected_summary.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RELEASE = Path(__file__).resolve().parent

USER_CODE = ["veet_tof_gate.py", "veet_tof_bands.py", "veet_tof_confidence_thresholds.json"]
ADVANCED_CODE = USER_CODE + [
    "veet_tof_gate_compare.py",
    "veet_tof_confidence_thresholds_v1_2026-08-12.json",
    "veet_tof_confidence_bench.py",
    "veet_tof_confidence_gui.py",
]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True,
                          text=True).stdout.strip()


def _stage_code(files: list[str], dest: Path, allow_dirty: bool) -> bool:
    dirty = [f for f in files if _git("status", "--porcelain", "--", f)]
    if dirty and not allow_dirty:
        sys.exit("Uncommitted changes in: " + ", ".join(dirty)
                 + "\nCommit them first, or pass --allow-dirty for a test build.")
    for f in files:
        if dirty:
            shutil.copy2(REPO / f, dest / f)
        else:
            data = subprocess.run(["git", "show", f"HEAD:{f}"], cwd=REPO, check=True,
                                  capture_output=True).stdout
            (dest / f).write_bytes(data)
    return bool(dirty)


def _curve_info(stage: Path) -> dict:
    code = (f"import sys; sys.path.insert(0, {str(stage)!r}); "
            "import json, veet_tof_bands as tb; f = tb.CONFIDENCE_FIT; "
            "print(json.dumps({'gate': tb.CONFIDENCE_GATE_VERSION, 'a': f.a, 'k': f.k, "
            "'floor': f.floor_min_raw, 'n': f.n_anchors_fit, "
            "'cutoff': tb.WEAK_UNBACKED_EXCLUDE_BELOW_MM}))")
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=stage, check=True,
                         capture_output=True, text=True)
    return json.loads(out.stdout)


def _write_version(stage: Path, package: str, dirty: bool) -> dict:
    info = _curve_info(stage)
    sha = hashlib.sha256((stage / "veet_tof_confidence_thresholds.json").read_bytes()).hexdigest()[:12]
    lines = [
        package,
        f"Built:            {date.today():%Y-%m-%d}",
        f"Code revision:    {_git('rev-parse', '--short', 'HEAD')}"
        + (" plus uncommitted changes (test build)" if dirty else ""),
        f"Gate version:     {info['gate']}",
        "Curve:            min_raw(d) = clip(ceil(a * d^-k), floor, 255), d in mm",
        f"                  a = {info['a']:.4g}, k = {info['k']:.3f}, floor = {info['floor']}, "
        f"{info['n']} bench anchors",
        f"Weak unbacked returns nearer than {info['cutoff']:g} mm are excluded",
        f"Thresholds file:  veet_tof_confidence_thresholds.json (sha256 {sha})",
    ]
    (stage / "VERSION.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return info


def _add_example(stage: Path, device: Path) -> None:
    csvs = [p for p in device.iterdir() if p.name.lower().endswith("sensor_data.csv")]
    if len(csvs) != 1:
        sys.exit(f"Expected one *Sensor_Data.csv in {device}, found {len(csvs)}")
    ex = stage / "example"
    ex.mkdir()
    shutil.copy2(csvs[0], ex / csvs[0].name)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-I", str(stage / "veet_tof_gate.py"), str(ex), "--out", tmp],
                       check=True, capture_output=True)
        shutil.copy2(Path(tmp) / "example" / "summary.txt", ex / "expected_summary.txt")


def _zip(stage: Path, top: str, out_dir: Path, stem: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / f"{stem}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, f"{top}/{p.relative_to(stage).as_posix()}")
    return zpath


def build(advanced: bool, paper: "Path | None", example: "Path | None", out_dir: Path,
          allow_dirty: bool) -> Path:
    kind = "advanced" if advanced else "user"
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        dirty = _stage_code(ADVANCED_CODE if advanced else USER_CODE, stage, allow_dirty)
        shutil.copy2(RELEASE / kind / "README.txt", stage / "README.txt")
        shutil.copy2(RELEASE / kind / "requirements.txt", stage / "requirements.txt")
        if paper:
            shutil.copy2(paper, stage / paper.name)
        info = _write_version(stage, "VEET TOF confidence gating" + (": advanced tools" if advanced else ""),
                              dirty)
        if example:
            _add_example(stage, example)
        top = f"VEET_TOF_Gating_v{info['gate']}" + ("_advanced" if advanced else "")
        return _zip(stage, top, out_dir, f"{top}_{date.today():%Y-%m-%d}" + ("_TEST" if dirty else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--advanced", action="store_true", help="Build the on-request advanced package")
    ap.add_argument("--paper", type=Path, help="White paper PDF (required for the standard package)")
    ap.add_argument("--example", type=Path, help="Device folder to ship as example/")
    ap.add_argument("--out", type=Path, default=RELEASE / "dist", help="Output folder (default release/dist)")
    ap.add_argument("--allow-dirty", action="store_true", help="Test build from uncommitted files")
    a = ap.parse_args()
    if not a.advanced and not a.paper:
        ap.error("--paper is required for the standard package")
    for p in (a.paper, a.example):
        if p and not p.exists():
            ap.error(f"{p} does not exist")
    print(build(a.advanced, a.paper, a.example, a.out, a.allow_dirty))


if __name__ == "__main__":
    main()
