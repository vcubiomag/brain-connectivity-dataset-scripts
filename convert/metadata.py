"""Sidecar fields that dcm2niix cannot know on its own.

Every function here is a pure overlay: given the sidecar dcm2niix wrote (plus
the exam-card ``ScanSpec`` it was validated against), it returns the fields to
merge in. See ``convert/writers.py`` for where these get applied to files on
disk.
"""

from __future__ import annotations

from convert.examcard import ScanSpec

REST_FIELDMAP = "rest_fmap"
DWI_FIELDMAP = "dwi_fmap"

# A PAR header carries far less than a DICOM one. These keys describe the EPI
# readout and geometry, which the DWI shares by construction with its own topup
# pair: both come from the same exam-card block, same matrix, same water-fat
# shift. Timing- and session-specific keys (TR, AcquisitionTime, SAR, SeriesNumber)
# are deliberately absent -- TR differs between the two and comes from the exam card.
READOUT_KEYS = (
    "MagneticFieldStrength",
    "Manufacturer",
    "ManufacturersModelName",
    "MRAcquisitionType",
    "ScanningSequence",
    "SequenceVariant",
    "ScanOptions",
    "PulseSequenceName",
    "SliceThickness",
    "SpacingBetweenSlices",
    "FlipAngle",
    "EchoTrainLength",
    "PartialFourierDirection",
    "PartialFourierEnabled",
    "AcquisitionMatrixPE",
    "ReconMatrixPE",
    "ParallelReductionFactorInPlane",
    "ParallelAcquisitionTechnique",
    "ParallelReductionFactorOutOfPlane",
    "WaterFatShift",
    "PixelBandwidth",
    "EstimatedEffectiveEchoSpacing",
    "EstimatedTotalReadoutTime",
    "PhaseEncodingAxis",
    "ImagingFrequency",
    "BodyPart",
    "PatientPosition",
    "InstitutionName",
    "InstitutionalDepartmentName",
)


def rebuild_parrec_sidecar(sidecar: dict, donor: dict, spec: ScanSpec) -> dict:
    """Fill in what dcm2niix could not read from a PAR header."""
    data = dict(sidecar)
    data.update({k: donor[k] for k in READOUT_KEYS if k in donor})
    data["RepetitionTime"] = spec.tr_ms / 1000.0
    data["SeriesDescription"] = data["ProtocolName"] = spec.protocol
    data["ReconstructedFrom"] = (
        "PAR/REC (the scanner's DICOM export for this series was empty)"
    )
    return data


def bold_metadata(spec: ScanSpec, sidecar: dict) -> dict:
    """Fields to overlay on a ``task-rest_run-*_bold.json`` sidecar."""
    return {
        "TaskName": "rest",
        "PhaseEncodingDirection": spec.phase_encoding_direction,
        "TotalReadoutTime": sidecar["EstimatedTotalReadoutTime"],
        "EffectiveEchoSpacing": sidecar["EstimatedEffectiveEchoSpacing"],
        "SliceTiming": spec.slice_timing,
        "MultibandAccelerationFactor": spec.mb_factor,
        "NumberOfVolumesDiscardedByScanner": spec.n_dummy_dynamics,
        "B0FieldSource": REST_FIELDMAP,
    }


def rest_fmap_metadata(spec: ScanSpec, sidecar: dict, bold_targets: list[str]) -> dict:
    """Fields to overlay on the resting-state topup pair's sidecars."""
    return {
        "PhaseEncodingDirection": spec.phase_encoding_direction,
        "TotalReadoutTime": sidecar["EstimatedTotalReadoutTime"],
        "IntendedFor": bold_targets,
        "B0FieldIdentifier": REST_FIELDMAP,
    }


def dwi_fmap_metadata(
    spec: ScanSpec, sidecar: dict, subject: str, has_dwi: bool
) -> dict:
    """Fields to overlay on the diffusion topup pair's sidecars.

    Three subjects have no usable diffusion series. Their topup pair is still
    real data, but it corrects nothing, so it gets no target and no identifier.
    """
    fields = {
        "PhaseEncodingDirection": spec.phase_encoding_direction,
        "TotalReadoutTime": sidecar["EstimatedTotalReadoutTime"],
    }
    if has_dwi:
        fields["IntendedFor"] = [f"bids::{subject}/dwi/{subject}_dwi.nii.gz"]
        fields["B0FieldIdentifier"] = DWI_FIELDMAP
    return fields


def dwi_metadata(spec: ScanSpec, sidecar: dict) -> dict:
    """Fields to overlay on ``dwi.json``."""
    return {
        # The exam card programs the DWI with the same fat shift as
        # TOPUP_P_DTI, i.e. "j" -- not "j-" as earlier pipelines assumed.
        "PhaseEncodingDirection": spec.phase_encoding_direction,
        "TotalReadoutTime": sidecar["EstimatedTotalReadoutTime"],
        "EffectiveEchoSpacing": sidecar["EstimatedEffectiveEchoSpacing"],
        "MultibandAccelerationFactor": spec.mb_factor,
        "B0FieldSource": DWI_FIELDMAP,
    }
