"""Read ANT Neuro eego ``.asc`` exports and build their BIDS sidecars.

Each subject's ``eeg.tar.zst`` holds ``task-{rest,fingertapping}_eeg.asc`` plus a
``.meta`` sidecar. The ``.asc`` is tab-separated ASCII: one header row of bipolar
channel labels (``"Fp1 - M2"``), then float rows in microvolts.

Note that the first line of every ``.meta`` names the original recording file,
which contains the participant's real name. Only ``SamplingFrequency`` is read
from it, and ``RecordingStart`` is deliberately ignored.

Nothing here writes to disk; see ``convert/writers.py`` for that.
"""

from __future__ import annotations

import re
import tarfile
from pathlib import Path

import mne
import numpy as np

# M2 is the reference, recorded against itself, so it is identically zero.
REFERENCE_CHANNEL = "M2"

POWER_LINE_FREQUENCY = 60

_SAMPLING_FREQUENCY = re.compile(r"^SamplingFrequency\s*=\s*([\d.]+)", re.M)

_MONTAGE = "standard_1020"
_COORDINATE_DESCRIPTION = (
    "Idealised 10-20 positions from the MNE 'standard_1020' template, fitted to "
    "fsaverage. Electrode locations were not digitised for these participants; "
    "these coordinates are nominal and should not be used for source localisation "
    "that assumes subject-specific geometry."
)


def read_archive(archive: Path) -> dict[str, bytes]:
    with tarfile.open(archive, "r:*") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}


def tasks_in_archive(members: dict[str, bytes]) -> list[str]:
    return sorted(
        name.removeprefix("task-").removesuffix("_eeg.asc")
        for name in members
        if name.endswith("_eeg.asc")
    )


def parse_sampling_frequency(meta: str) -> float:
    match = _SAMPLING_FREQUENCY.search(meta)
    if match is None:
        raise ValueError("no SamplingFrequency")
    return float(match.group(1))


def read_channel_names(header: str) -> list[str]:
    """``"Fp1 - M2\\tFpz - M2\\t..."`` -> ``["Fp1", "Fpz", ...]``."""
    return [
        field.split(" - ")[0].strip() for field in header.split("\t") if field.strip()
    ]


def read_asc(blob: bytes, sampling_frequency: float) -> mne.io.RawArray:
    text = blob.decode("latin1")
    header, _, body = text.partition("\n")

    names = read_channel_names(header)
    samples = np.loadtxt(
        body.splitlines(), delimiter="\t", usecols=range(len(names)), dtype=np.float64
    )

    info = mne.create_info(names, sampling_frequency, ch_types="eeg")
    raw = mne.io.RawArray(samples.T * 1e-6, info, verbose="ERROR")  # uV -> V for MNE
    raw.set_meas_date(None)  # the recording date is identifying
    if REFERENCE_CHANNEL in raw.ch_names:
        raw.drop_channels([REFERENCE_CHANNEL])
    return raw


def channels_table(raw: mne.io.RawArray) -> list[dict]:
    return [
        {
            "name": name,
            "type": "EEG",
            "units": "uV",
            "sampling_frequency": f"{raw.info['sfreq']:g}",
            "reference": REFERENCE_CHANNEL,
            "status": "good",
        }
        for name in raw.ch_names
    ]


def eeg_sidecar(raw: mne.io.RawArray, task: str) -> dict:
    return {
        "TaskName": task,
        "SamplingFrequency": raw.info["sfreq"],
        "EEGReference": REFERENCE_CHANNEL,
        "PowerLineFrequency": POWER_LINE_FREQUENCY,
        "Manufacturer": "ANT Neuro",
        "ManufacturersModelName": "eego",
        "EEGChannelCount": len(raw.ch_names),
        "EOGChannelCount": 0,
        "ECGChannelCount": 0,
        "EMGChannelCount": 0,
        "MiscChannelCount": 0,
        "TriggerChannelCount": 0,
        "RecordingType": "continuous",
        "RecordingDuration": round(raw.n_times / raw.info["sfreq"], 3),
        "SoftwareFilters": "n/a",
        "HardwareFilters": "n/a",
        "SubjectArtefactDescription": "n/a",
    }


def electrode_positions(raw: mne.io.RawArray) -> list[dict]:
    montage = mne.channels.make_standard_montage(_MONTAGE)
    positions = montage.get_positions()["ch_pos"]

    rows = []
    for name in raw.ch_names:
        xyz = positions.get(name)
        rows.append(
            {"name": name, "x": "n/a", "y": "n/a", "z": "n/a"}
            if xyz is None
            else {
                "name": name,
                "x": f"{xyz[0]:.6f}",
                "y": f"{xyz[1]:.6f}",
                "z": f"{xyz[2]:.6f}",
            }
        )
    return rows


def coordsystem_sidecar() -> dict:
    return {
        "EEGCoordinateSystem": "Other",
        "EEGCoordinateUnits": "m",
        "EEGCoordinateSystemDescription": _COORDINATE_DESCRIPTION,
    }
