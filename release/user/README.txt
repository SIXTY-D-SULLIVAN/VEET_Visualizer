VEET TOF CONFIDENCE GATING
==========================

This package applies the distance-dependent confidence gate described in the
enclosed white paper to VEET 2 recordings. It reads the time-of-flight (TOF)
data in a recording, decides which zone readings to trust, and writes the
results as plain CSV and text files.

Contents
--------
  README.txt                            this file
  VERSION.txt                           gate version, curve and code revision
  VEET_TOF_Confidence_Gating_*.pdf      the white paper
  requirements.txt                      the one Python package needed (numpy)
  veet_tof_gate.py                      the command you run
  veet_tof_bands.py                     the gating method (used by the command)
  veet_tof_confidence_thresholds.json   the confidence curve
  example/                              (if present) a short recording and the
                                        output it should produce

Keep the three .py/.json files together in one folder.


1. INSTALL (once)
-----------------
You need Python 3.10 or newer (https://www.python.org/downloads/).
On Windows, tick "Add python.exe to PATH" in the installer.

Open a terminal (Windows: Start menu > "Terminal" or "Command Prompt"),
change to the folder you unzipped this package into, and install numpy:

    cd "C:\path\to\VEET_TOF_Gating"
    python -m pip install -r requirements.txt

On macOS or Linux, use "python3" in place of "python".


2. RUN ON A RECORDING
---------------------
Point the command at a VEET device folder, i.e. the folder that contains
a file ending in "Sensor_Data.csv":

    python veet_tof_gate.py "D:\VEET data\25060544-4"

You can give several folders at once, or the Sensor_Data.csv file itself.
Results go in a new "tof_gated" folder inside each device folder. To put
them somewhere else, add  --out "D:\results"  (each recording then gets
its own subfolder there).

Tip: on Windows you can type  python veet_tof_gate.py  followed by a space,
then drag the device folder from File Explorer into the terminal window.

If example/ is included, check your install first:

    python veet_tof_gate.py example --out example_check

and compare example_check\example\summary.txt with example\expected_summary.txt.
Apart from the "Written" timestamp line they should match.


3. WHAT YOU GET (in tof_gated/)
-------------------------------
summary.txt
    Start here. The recording's details, the gate parameters to quote
    (gate version, a, k), and the headline results: share of zone-time kept
    and excluded, median and mean vergence, the share of valid time in
    each reporting band (< 10 cm up to >= 2 m), and, for each per-frame
    summary, the share of samples and hours nearer than 40 cm and 20 cm.

bands.csv
    One row per reporting band: distance and dioptre range, valid
    zone-hours, and percent of all valid zone-time.

dioptric_histogram.csv
    Valid zone-hours in 0.25 D bins from 0 to 10 D; the last row is
    everything nearer than 10 cm.

per_frame.csv
    One row per sample. The distance columns are the white paper's named
    per-frame summaries (Section 3.5), each in mm and in diopters (D):
      time_utc, time_utc_s   sample time (ISO text, and seconds since 1970)
      valid_zones            zones (of 48) the gate accepted
      occluded_zones         accepted zones nearer than 10 cm (sensor covered
                             or touched; left out of every summary below)
      ambiguous_zones        zones excluded because neither return could be
                             trusted
      median_mm, median_D    field_median: median over all accepted zones
      nearest_mm, nearest_D  nearest: the nearest accepted zone
      nearest_confirmed_mm/_D
                             nearest_confirmed: the nearest accepted zone that
                             a neighbouring accepted zone agrees with (within
                             15% of its distance), so one stray zone cannot
                             set the value
      central_median_mm/_D   central_median: median of the accepted zones in
                             the central 4 x 4 (straight ahead of the head;
                             not necessarily where the eyes are looking)
      near_fraction          share of accepted zones nearer than 40 cm (0-1)
    Distance columns are blank when no zone is used. "No return" (nothing in
    range) is coded as 2000 mm = 0.5 D.

    If you want one number per sample, such as "distance to the closest
    object", use one of these columns rather than computing your own, and
    name the summary when you report results: on the same data they differ
    several-fold. All of them describe the scene in front of the wearer; the
    sensor does not track the eyes, so none says where the wearer is looking. Turning samples into near-work episodes (minimum duration,
    gaps allowed) is not defined by this method; state the rule you use.

gated_arrays.npz
    For your own analysis in Python: per-zone resolved distance (z_mm),
    the accepted-zone mask (valid), the ambiguous mask, sample times, and
    the gate parameters (meta_json). Load with numpy.load().


4. USING IT IN YOUR OWN CODE
----------------------------
    import veet_tof_bands as tb

    rec = tb.load_recording(r"D:\VEET data\25060544-4")
    z, conf, ambiguous = tb.resolve_dual_return(
        rec.z1_mm, rec.conf1_raw, rec.z2_mm, rec.conf2_raw)
    valid = tb.analysis_mask(z, conf)          # (samples, 8, 8), True = accepted
    diopters = tb.to_diopters(z)               # vergence, far capped at 0.5 D
    hist = tb.dioptric_histogram(z, conf, rec.sample_period_s)

White paper Section 7 explains each step.


5. REPORTING RESULTS
--------------------
Quote the gate version and the curve's a and k from summary.txt (or
VERSION.txt) with any results. Results from different curves are not
directly comparable. No wear-time filtering is applied: time the device
spends off the face is included, so remove it before computing exposure
metrics.


6. TROUBLESHOOTING
------------------
"python is not recognized"      Python is not on PATH. Reinstall with "Add
                                python.exe to PATH" ticked, or use "py" in
                                place of "python" on Windows.
"No module named numpy"         Run the install step in section 1.
"No *Sensor_Data.csv found"     The folder given is not a device folder; pick
                                the folder that contains the Sensor_Data.csv.
"No TOF rows found"             The recording has no TOF data (TOF sensor
                                disabled or recording too short).


Tools for comparing against the old fixed threshold and for re-deriving the
curve from bench recordings are available on request.
