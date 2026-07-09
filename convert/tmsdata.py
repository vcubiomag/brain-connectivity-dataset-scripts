"""Readers for the non-Spike2 parts of each subject's TMS archive.

The archive holds three views of the same session:

* ``spike2.smrx`` -- the input-output curve: two 2 kHz EMG channels gated into one
  ~1 s sweep per stimulus, plus an event channel with the 120 trigger times.
  Exported to ``spike2.npz`` out-of-band by ``tools/smrx_export.py``.
* ``mep.xlsx`` -- either the lab's scored MEP amplitudes (a 121x2 table) or, for
  most subjects, only the randomisation grid (20x6) of stimulator intensities.
* ``emg.csv`` -- a *separate* Delsys Trigno recording of the threshold-hunting
  block: ~30 stimuli at a fixed 10 s interval, not the input-output curve.
"""

from __future__ import annotations

import io
import json
import re
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_XLSX_CELL = re.compile(r'<c r="([A-Z]+)\d+"[^>]*>(?:<v>([^<]*)</v>)?</c>')
_XLSX_ROW = re.compile(r"<row[^>]*>(.*?)</row>", re.S)

# Every subject received the same six intensities, as multiples of their resting
# motor threshold, twenty times each in a randomised order.
INTENSITY_STEPS = (0.8, 1.0, 1.2, 1.4, 1.5, 1.6)
N_PULSES = 120


def read_xlsx(blob: bytes) -> list[dict[str, str]]:
    """Rows of sheet 1 as ``{column letter: raw value}``; blank cells are dropped."""
    sheet = zipfile.ZipFile(io.BytesIO(blob)).read("xl/worksheets/sheet1.xml").decode()
    return [
        {k: v for k, v in _XLSX_CELL.findall(row) if v}
        for row in _XLSX_ROW.findall(sheet)
    ]


def read_tms_archive(archive: Path) -> dict[str, bytes]:
    with tarfile.open(archive, "r:*") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}


@dataclass(frozen=True)
class MepSheet:
    """Whatever ``mep.xlsx`` turned out to contain."""

    schema: str  # "amplitude" | "grid"
    intensities: np.ndarray  # %MSO, in the order delivered
    amplitudes: np.ndarray | None  # peak-to-peak uV, scored by the lab


def parse_mep_sheet(blob: bytes) -> MepSheet:
    """Classify and read ``mep.xlsx``.

    Two incompatible sheets ship under this name. The amplitude table has a
    ``Var1``/``Var2`` string header and one row per pulse. The randomisation grid
    is bare numbers, 20 rows x 6 intensities, and reads **column-major**: that
    ordering reproduces the amplitude table's intensity sequence exactly, whereas
    row-major does not. Some grids are padded out to twelve empty columns, and
    one subject's sheet carries a stray ``RMT=50`` annotation off to the side.
    """
    rows = read_xlsx(blob)

    if len(rows) > N_PULSES:  # header row + one row per pulse
        pulses = rows[1:]
        return MepSheet(
            schema="amplitude",
            intensities=np.array([round(float(r["B"])) for r in pulses], dtype=int),
            amplitudes=np.array([float(r["A"]) for r in pulses], dtype=float),
        )

    grid = [[float(v) for col, v in sorted(r.items()) if _is_number(v)] for r in rows]
    width = min(len(r) for r in grid)
    columns = np.array([r[:width] for r in grid], dtype=float)
    return MepSheet(
        schema="grid",
        intensities=columns.T.ravel().round().astype(int),  # column-major
        amplitudes=None,
    )


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def read_trigno_csv(blob: bytes) -> tuple[np.ndarray, np.ndarray, dict]:
    """Parse a Delsys Trigno Discover export into ``(time_s, emg_mV, header)``.

    Trigno 2.x inserts a wide annotation-column header after the sampling-rate
    line. Those columns are empty on every data row, so only the first two are read.
    """
    text = blob.decode("latin1")
    lines = text.splitlines()

    header: dict[str, object] = {}
    for line in lines[:8]:
        if line.startswith("Application:"):
            header["device_version"] = line.split(",", 1)[1].strip()
        elif line.startswith("Collection Length"):
            header["duration"] = float(line.split(",")[1])
        elif line.startswith("Mini Sensor"):
            header["sensor_id"] = line.split("(")[1].rstrip(")")
        elif line.startswith("sensor mode:"):
            header["sensor_mode"] = int(line.split(":")[1])
        elif "Hz" in line:
            header["sampling_frequency"] = float(line.replace(",", "").split()[0])
            break

    start = next(i for i, line in enumerate(lines) if "Hz" in line) + 1
    if lines[start].lstrip().startswith(","):
        start += 1  # Trigno 2.x annotation header

    data = np.array(
        [
            [float(field) for field in line.split(",")[:2]]
            for line in lines[start:]
            if line and not line.startswith(",")
        ]
    )
    return data[:, 0], data[:, 1], header


# Spike2 export, written by tools/smrx_export.py.
@dataclass(frozen=True)
class Spike2Recording:
    triggers: np.ndarray  # stimulus times, seconds
    sweeps: np.ndarray  # (n_triggers, n_samples) uV, one gated sweep per stimulus
    sampling_frequency: float
    trigger_index: int  # sample within each sweep at which the trigger fell


# Spike2's trigger tick leads the coil discharge, so the MEP peaks around +83 ms
# rather than the ~20 ms a raw stimulus artefact would imply. The lab's scored
# amplitudes are reproduced (r = 0.9999) by taking peak-to-peak across the whole
# post-trigger half of the sweep, which is what this window is.
MEP_WINDOW_S = (0.0, 0.5)


def load_spike2(npz: Path) -> Spike2Recording:
    data = np.load(npz)
    meta = json.loads(str(data["meta"]))

    waveforms = [
        c
        for c in meta["channels"]
        if c["kind"] in ("Adc", "RealWave") and c["n_sweeps"]
    ]
    events = [
        c
        for c in meta["channels"]
        if c["kind"].startswith("Event") and c.get("n_events")
    ]
    if not waveforms or not events:
        raise ValueError(f"{npz}: expected at least one waveform and one event channel")

    # Channel 0 is the target-muscle electrode throughout: later sessions title it
    # 'Sensor1', earlier ones leave it blank, but it is always the scored channel.
    emg = min(waveforms, key=lambda c: c["channel"])
    trigger_channel = min(events, key=lambda c: c["channel"])

    triggers = data[f"ch{trigger_channel['channel']}_event_s"]
    sweeps = data[f"ch{emg['channel']}_sweeps"].astype(np.float64)
    starts = data[f"ch{emg['channel']}_sweep_start_s"]
    fs = emg["sampling_frequency"]

    if len(starts) != len(triggers):
        raise ValueError(f"{npz}: {len(starts)} sweeps but {len(triggers)} triggers")

    return Spike2Recording(
        triggers=triggers,
        sweeps=sweeps,
        sampling_frequency=fs,
        trigger_index=int(round(float(np.median(triggers - starts)) * fs)),
    )


def score_meps(recording: Spike2Recording) -> np.ndarray:
    """Peak-to-peak MEP amplitude per stimulus, in microvolts."""
    fs = recording.sampling_frequency
    lo, hi = MEP_WINDOW_S
    a = recording.trigger_index + int(lo * fs)
    b = recording.trigger_index + int(hi * fs)
    return np.ptp(recording.sweeps[:, a:b], axis=1)


def read_waveform_channels(npz: Path) -> list[np.ndarray]:
    """Every waveform channel's sweeps, ravelled in channel order.

    Channel 0 is the scored target-muscle electrode (see `load_spike2`); any
    others are unscored auxiliary sensors, published for completeness.
    """
    data = np.load(npz)
    meta = json.loads(str(data["meta"]))
    waveforms = sorted(
        c["channel"]
        for c in meta["channels"]
        if c["kind"] in ("Adc", "RealWave") and c["n_sweeps"]
    )
    return [data[f"ch{c}_sweeps"].ravel() for c in waveforms]
