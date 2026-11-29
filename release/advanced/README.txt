VEET TOF CONFIDENCE GATING: ADVANCED TOOLS
==========================================

This package contains everything in the standard package (veet_tof_gate.py,
veet_tof_bands.py and the curve; see the white paper, Section 7) plus tools
for two further jobs:

  A. Comparing the new gate against the old fixed threshold on your own
     recordings, to see exactly what changes.
  B. Re-deriving or checking the confidence curve from bench recordings.

Install (once), from the folder you unzipped this into:

    python -m pip install -r requirements.txt

PySide6 is only needed for the bench GUI. Keep all the files in one folder.


A. COMPARE OLD AND NEW GATES
----------------------------
    python veet_tof_gate_compare.py "D:\VEET data\25060544-4"

Runs the recording through the frozen pre-curve gate
(veet_tof_confidence_thresholds_v1_2026-08-12.json) and the current curve
(veet_tof_confidence_thresholds.json), and writes to
<device folder>\gate_comparison\:

  gate_compare_report.md   tables: outcome shares, kept zone-time, vergence
                           and band hours under each gate; which zone-frames
                           change and at what distance; and whether the
                           changed readings look like real surfaces (agree
                           with neighbours and with the previous sample) or
                           like phantoms
  gate_compare.png         the same, as charts

Options: --baseline FILE and --candidate FILE compare any two thresholds
files; --out-dir sets the output folder. This is the tool behind white paper
Section 5.


B. BENCH: RE-DERIVE OR CHECK THE CURVE
--------------------------------------
Input is a folder of bench recordings: one CSV per distance, each of a flat
object held in front of the sensor, with the distance in the file name
(for example "450mm_Book.csv": the file name starts with the
nominal distance in mm, then "_"). See white paper Section 4 for the method.

GUI (easiest):

    python veet_tof_confidence_gui.py

Pick the data folder, choose an object preset or enter the object's width,
height and file-name filter, and click Run. The presets reproduce the white
paper's bench runs.

Command line, fitting a curve:

    python veet_tof_confidence_bench.py --data-dir "D:\bench" ^
        --object-label "Book" --file-include book --file-exclude 30deg ^
        --object-w-mm 430 --object-h-mm 230

Command line, checking an object against the current curve without fitting
to it (as the white paper does for the hand):

    python veet_tof_confidence_bench.py --data-dir "D:\bench" ^
        --object-label "Hand" --file-include hand ^
        --object-w-mm 120 --object-h-mm 190 --validate-only

Outputs (in <data folder>\<object label>_threshold_analysis\ unless --out-dir
is given): a
spatial view per distance with the object's located footprint, a per-point
table of object and background confidence, a plot of the fitted curve against
the current one, and candidate thresholds files.

To use a candidate curve, copy its anchors into
veet_tof_confidence_thresholds.json (or pass --thresholds to
veet_tof_gate.py), then run tool A with --candidate FILE on a few recordings
to see what it changes. Any change to the curve changes a and k: quote the new values with
results.

Run  python veet_tof_confidence_bench.py --help  for every option.
