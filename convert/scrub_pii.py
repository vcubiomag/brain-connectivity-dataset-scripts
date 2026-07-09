"""De-identification rules applied to every sidecar and NIfTI header.

Pure transforms only -- see ``convert/writers.py`` for the directory walk that
applies them to a built ``bids/`` tree.
"""

from __future__ import annotations

import re

# Keys dcm2niix copies out of the DICOM header that identify the site, the
# scanner, or the session. `-ba y` already suppresses the patient-level tags.
PII_KEYS = frozenset(
    {
        "InstitutionAddress",
        "DeviceSerialNumber",
        "StationName",
        "ProcedureStepDescription",
        "StudyDescription",
        "EMGSensorID",
        "AcquisitionTime",  # wall-clock time of day; only needed to match physlogs
        "AcquisitionDateTime",
    }
)

# Not identifying, just dcm2niix's guess at where the file belongs. It disagrees
# with the layout this script produces, so shipping it would only mislead.
DEBUG_KEYS = frozenset({"BidsGuess"})

_DROP_KEYS = PII_KEYS | DEBUG_KEYS

# Anything matching this that is not explicitly allowed is a bug in the denylist,
# so it fails the build rather than shipping.
SUSPICIOUS_KEY = re.compile(
    r"(Patient|Physician|Operator|Accession|.*UID$|.*Address$|.*Date.*|BirthDate|Referring)",
    re.IGNORECASE,
)
ALLOWED_KEYS = frozenset({"PatientPosition"})


def scrub(node):
    """Recursively drop identifying keys from a JSON-like sidecar structure."""
    if isinstance(node, dict):
        return {k: scrub(v) for k, v in node.items() if k not in _DROP_KEYS}
    if isinstance(node, list):
        return [scrub(v) for v in node]
    return node


def _all_keys(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _all_keys(value)
    elif isinstance(node, list):
        for value in node:
            yield from _all_keys(value)


def suspicious_keys(node) -> list[str]:
    """Keys that look identifying but were not covered by `scrub`."""
    return [
        key
        for key in _all_keys(node)
        if SUSPICIOUS_KEY.match(key) and key not in ALLOWED_KEYS and key not in PII_KEYS
    ]


# NIfTI-1 header layout: 348 bytes, magic at 344, `descrip` (80 chars) at 148 and
# `aux_file` (24 chars) at 228. dcm2niix packs the echo time and the wall-clock
# acquisition time into `descrip` ("TE=30;Time=144615.360").
NIFTI1_HEADER_SIZE = 348
_DESCRIP = slice(148, 228)
_AUX_FILE = slice(228, 252)


def blank_nifti_header(payload: bytes) -> bytes | None:
    """Zero the free-text NIfTI header fields, leaving the voxel data untouched.

    Returns the patched payload, or ``None`` if there was nothing to blank.
    Patching the header bytes (rather than rewriting through nibabel) keeps the
    data bit-for-bit identical -- nibabel would recompute the integer scale
    factors, requantising every voxel.
    """
    if int.from_bytes(payload[:4], "little") != NIFTI1_HEADER_SIZE:
        raise ValueError("not a NIfTI-1 image")
    if not payload[_DESCRIP].strip(b"\0") and not payload[_AUX_FILE].strip(b"\0"):
        return None

    patched = bytearray(payload)
    patched[_DESCRIP] = b"\0" * 80
    patched[_AUX_FILE] = b"\0" * 24
    return bytes(patched)
