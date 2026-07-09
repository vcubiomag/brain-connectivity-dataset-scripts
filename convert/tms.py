"""Build the BIDS-adjacent ``tms/`` sidecars from a Spike2 input-output curve.

BIDS has no TMS-EMG modality, so this layout is a local extension, described in
``tms.json`` and excluded from validation via ``.bidsignore``.

The source is ``spike2.npz`` (exported from Spike2 by ``tools/smrx_export.py``):
two 2 kHz EMG channels, gated into one 1 s sweep per stimulus, and an event
channel with the trigger times. Stimulator intensities come from ``mep.xlsx``.

Nothing here writes to disk; see ``convert/writers.py`` for that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from convert.tmsdata import (
    MEP_WINDOW_S,
    N_PULSES,
    MepSheet,
    Spike2Recording,
    score_meps,
)

TARGET_MUSCLE = "first dorsal interosseous (FDI)"

COIL_PLACEMENT = {
    "CoilModel": "Magstim 70mm Figure-8",
    "CoilManufacturer": "Magstim",
    "CoilFile": "Magstim_70mm_Fig8.ccd",
    "StimulatorModel": "Magstim BiStim^2",
    "TargetLocation": "left primary motor cortex (M1)",
    "TargetLandmark": "C3",
    "OrientationReference": "CP3",
    "CoilToScalpDistance": 4.0,
    "CoilToScalpDistanceUnit": "mm",
    "TargetMuscle": TARGET_MUSCLE,
    "TargetMuscleSide": "right",
}


@dataclass(frozen=True)
class TmsResult:
    """Whatever the Spike2 recording and mep.xlsx could establish for one subject."""

    amplitudes: np.ndarray
    n_triggers: int
    sheet: MepSheet | None
    intensities: np.ndarray | None
    lab_amplitudes: np.ndarray | None
    reason: str | None
    agreement: str


def analyze_subject(recording: Spike2Recording, sheet: MepSheet | None) -> TmsResult:
    """Score the MEPs and, where possible, match pulses to their intensities.

    The intensity sequence is positional: the Nth pulse got the Nth intensity.
    If the recording holds a different number of triggers than the sheet plans
    for, there is no defensible way to say which pulse was which -- sub-004 has
    an unscored extra stimulus, sub-019 is missing four -- so we publish the
    measured MEPs and leave the intensities out rather than guess an alignment.
    """
    amplitudes = score_meps(recording)
    n_triggers = len(recording.triggers)

    intensities = lab_amplitudes = None
    reason = None
    if sheet is None:
        reason = "no mep.xlsx in the session archive"
    elif n_triggers != len(sheet.intensities):
        reason = (
            f"the Spike2 recording holds {n_triggers} triggers but mep.xlsx describes "
            f"{len(sheet.intensities)} pulses, so pulses cannot be matched to intensities"
        )
    else:
        intensities = sheet.intensities
        lab_amplitudes = sheet.amplitudes

    return TmsResult(
        amplitudes=amplitudes,
        n_triggers=n_triggers,
        sheet=sheet,
        intensities=intensities,
        lab_amplitudes=lab_amplitudes,
        reason=reason,
        agreement=agreement(amplitudes, lab_amplitudes),
    )


def agreement(measured: np.ndarray, lab: np.ndarray | None) -> str:
    """Correlation against the study's own scored amplitudes, where they exist."""
    if lab is None:
        return "n/a"
    r = float(np.corrcoef(measured, lab)[0, 1])
    median_error = float(np.median(np.abs(measured - lab) / np.maximum(lab, 1.0)))
    return f"r={r:.6f} median_rel_err={median_error:.2%}"


def qc_record(subject: str, result: TmsResult) -> dict:
    return {
        "participant_id": subject,
        "n_triggers": result.n_triggers,
        "n_pulses_expected": N_PULSES,
        "mep_sheet": result.sheet.schema if result.sheet else "none",
        "intensities": "yes" if result.intensities is not None else "no",
        "reason": result.reason or "",
        "lab_amplitude_agreement": result.agreement,
    }


def sweep_times(recording: Spike2Recording) -> np.ndarray:
    """Absolute time, within the Spike2 recording, of every sample in every sweep."""
    fs = recording.sampling_frequency
    sweep_len = recording.sweeps.shape[1]
    starts = recording.triggers - recording.trigger_index / fs
    return (starts[:, None] + np.arange(sweep_len) / fs).ravel()


def emg_table(times: np.ndarray, channels: list[np.ndarray]) -> np.ndarray:
    return np.column_stack([times, *channels])


def emg_sidecar(recording: Spike2Recording, n_channels: int) -> dict:
    columns = {
        "time": {
            "Description": "Time from the start of the Spike2 recording",
            "Units": "s",
        },
        "emg_1": {
            "Description": (
                f"Surface EMG from the target muscle, {TARGET_MUSCLE}. This is the "
                "channel the study scored: its peak-to-peak amplitudes reproduce the "
                "lab's own MEP measurements with r > 0.999."
            ),
            "Units": "uV",
        },
    }
    if n_channels > 1:
        columns["emg_2"] = {
            "Description": "Surface EMG from the second Trigno sensor; muscle not recorded.",
            "Units": "uV",
        }

    return {
        "TaskName": "iocurve",
        "TaskDescription": (
            "TMS input-output curve: 120 single pulses at six intensities "
            "(0.8, 1.0, 1.2, 1.4, 1.5, 1.6 x resting motor threshold), twenty "
            "each, delivered in a randomised order roughly every 5 s."
        ),
        "SamplingFrequency": recording.sampling_frequency,
        "StartTime": 0,
        "RecordingType": "epoched",
        "EpochLength": recording.sweeps.shape[1] / recording.sampling_frequency,
        "Columns": columns,
        "EMGRecordingDevice": "CED Power1401 / Spike2",
        "EMGPlacementScheme": "belly-tendon montage over the target muscle",
        "TargetMuscle": TARGET_MUSCLE,
        "Notes": (
            "The amplifier recorded in gated sweeps, one per stimulus, so `time` "
            "jumps between sweeps. The trigger channel leads the coil discharge, "
            "which is why MEPs peak around 80 ms after each onset in events.tsv."
        ),
    }


def events_table(
    onsets: np.ndarray,
    amplitudes: np.ndarray,
    intensities: np.ndarray | None,
    lab_amplitudes: np.ndarray | None,
    rmt: float | None,
) -> list[dict]:
    columns = ["onset", "duration", "trial_type", "mep_amplitude_uv"]
    if intensities is not None:
        columns[3:3] = ["intensity_pct_mso", "intensity_pct_rmt"]
    if lab_amplitudes is not None:
        columns.append("mep_amplitude_uv_lab")

    rows = []
    for i, onset in enumerate(onsets):
        row = {"onset": f"{onset:.4f}", "duration": "0", "trial_type": "tms_pulse"}
        if intensities is not None:
            mso = int(intensities[i])
            row["intensity_pct_mso"] = str(mso)
            row["intensity_pct_rmt"] = str(round(mso / rmt * 100)) if rmt else "n/a"
        row["mep_amplitude_uv"] = f"{amplitudes[i]:.4f}"
        if lab_amplitudes is not None:
            row["mep_amplitude_uv_lab"] = f"{lab_amplitudes[i]:.4f}"
        rows.append({col: row[col] for col in columns})
    return rows


def events_sidecar(
    has_intensity: bool, has_lab_amplitudes: bool, reason: str | None
) -> dict:
    info: dict = {
        "onset": {
            "Description": "Trigger time within the Spike2 recording",
            "Units": "s",
        },
        "duration": {
            "Description": "Single pulse; modelled as instantaneous",
            "Units": "s",
        },
        "trial_type": {
            "Description": "Event kind",
            "Levels": {"tms_pulse": "Single TMS pulse"},
        },
        "mep_amplitude_uv": {
            "Description": (
                "Peak-to-peak amplitude of emg_1 over "
                f"{MEP_WINDOW_S[0] * 1000:.0f}-{MEP_WINDOW_S[1] * 1000:.0f} ms after the trigger"
            ),
            "Units": "uV",
        },
    }
    if has_intensity:
        info["intensity_pct_mso"] = {
            "Description": "Stimulator output for this pulse",
            "Units": "% of maximum stimulator output",
        }
        info["intensity_pct_rmt"] = {
            "Description": "Stimulator output relative to the resting motor threshold",
            "Units": "% RMT",
        }
    elif reason:
        info["IntensityUnavailable"] = reason
    if has_lab_amplitudes:
        info["mep_amplitude_uv_lab"] = {
            "Description": "The study's own scored amplitude, from mep.xlsx",
            "Units": "uV",
        }
    return info


def coilplacement(rmt: float | None) -> dict:
    placement = dict(COIL_PLACEMENT)
    if rmt is not None:
        placement["RestingMotorThreshold"] = int(rmt)
        placement["RestingMotorThresholdUnit"] = "% MSO"
    return placement


def threshold_table(time: np.ndarray, emg_mv: np.ndarray) -> np.ndarray:
    return np.column_stack([time, emg_mv * 1000.0])  # mV -> uV


def threshold_sidecar(header: dict) -> dict:
    """Describe the Delsys Trigno recording that precedes the input-output curve.

    A separate device recorded a separate block: roughly thirty stimuli at a fixed
    10 s interval, delivered in threes at ascending intensities. The stimulator
    output was never logged for these pulses, so there are no events to publish --
    only the EMG.
    """
    return {
        "TaskName": "threshold",
        "TaskDescription": (
            "A Delsys Trigno recording, separate from the Spike2 input-output curve: "
            "approximately thirty single pulses at a fixed 10 s interval, in groups of "
            "three at ascending stimulator intensities. The intensities themselves were "
            "not recorded, so no events.tsv accompanies this file."
        ),
        "SamplingFrequency": header["sampling_frequency"],
        "StartTime": 0,
        "RecordingType": "continuous",
        "RecordingDuration": header["duration"],
        "Columns": {
            "time": {
                "Description": "Time from the start of the recording",
                "Units": "s",
            },
            "emg_1": {
                "Description": f"Surface EMG from the target muscle, {TARGET_MUSCLE}. "
                "Recorded in mV and rescaled to uV.",
                "Units": "uV",
            },
        },
        "EMGRecordingDevice": "Delsys Trigno Discover",
        "EMGRecordingDeviceVersion": header["device_version"],
        "TargetMuscle": TARGET_MUSCLE,
        "Notes": (
            "Responses approach the sensor's +/-11 mV input range at the higher "
            "intensities, so the largest peak-to-peak values are compressed."
        ),
    }
