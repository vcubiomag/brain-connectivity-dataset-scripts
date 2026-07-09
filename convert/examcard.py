"""Decoder for Philips ``.ExamCard`` scanner protocol files.

An ExamCard is a SOAP/XML envelope using multiref encoding (``href="#ref-N"``
pointing at a sibling carrying ``id="ref-N"``). Each ``ECInstrument`` node holds
one scan, whose ``ScanProcedure/parameterData`` is a base64 blob in Philips'
binary parameter format:

    offset 0    header: 8 x uint32, hdr[7] = number of entries
    offset 32   entry table: N records x 50 bytes
                  name[34]  NUL-padded
                  uint32    type   (0=float32, 1=int32, 2=char[81], 4=enum)
                  uint32    count
                  uint32    enum_ref
                  uint32    value_ref

``value_ref`` and ``enum_ref`` are *relative* offsets, resolved against the
position of their own field within the record -- not against the file start.
An enum's ``enum_ref`` points at a comma-separated string of option names that
the stored int indexes into.
"""

from __future__ import annotations

import base64
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_HEADER_LEN = 32
_ENTRY_LEN = 50
_NAME_LEN = 34
_STRING_LEN = 81

# Byte offsets of `enum_ref` and `value_ref` within a 50-byte entry record.
_ENUM_REF_POS = _NAME_LEN + 8
_VALUE_REF_POS = _NAME_LEN + 12

_TYPE_FLOAT32 = 0
_TYPE_INT32 = 1
_TYPE_STRING = 2
_TYPE_ENUM = 4


def _decode_blob(blob: bytes) -> dict[str, Any]:
    n_entries = struct.unpack_from("<I", blob, 28)[0]
    params: dict[str, Any] = {}

    for i in range(n_entries):
        entry = _HEADER_LEN + i * _ENTRY_LEN
        name = blob[entry : entry + _NAME_LEN].split(b"\0", 1)[0].decode("latin1")
        typ, count, enum_ref, value_ref = struct.unpack_from(
            "<4I", blob, entry + _NAME_LEN
        )

        addr = (entry + _VALUE_REF_POS + value_ref) & 0xFFFFFFFF

        if typ in (_TYPE_INT32, _TYPE_ENUM):
            values: list[Any] = list(struct.unpack_from(f"<{count}i", blob, addr))
        elif typ == _TYPE_FLOAT32:
            values = list(struct.unpack_from(f"<{count}f", blob, addr))
        elif typ == _TYPE_STRING:
            values = [
                blob[addr + _STRING_LEN * k : addr + _STRING_LEN * (k + 1)]
                .split(b"\0", 1)[0]
                .decode("latin1")
                for k in range(count)
            ]
        else:
            continue

        if typ == _TYPE_ENUM:
            enum_addr = (entry + _ENUM_REF_POS + enum_ref) & 0xFFFFFFFF
            options = (
                blob[enum_addr : enum_addr + _STRING_LEN]
                .split(b"\0", 1)[0]
                .decode("latin1")
                .split(",")
            )
            values = [options[v] if 0 <= v < len(options) else v for v in values]

        params[name] = values[0] if count == 1 else values

    return params


def _resolve(element: ET.Element, by_id: dict[str, ET.Element]) -> ET.Element:
    href = element.get("href")
    return by_id.get(href[1:], element) if href else element


def _find_descendant(
    element: ET.Element,
    tag: str,
    by_id: dict[str, ET.Element],
    seen: set[int] | None = None,
) -> ET.Element | None:
    seen = set() if seen is None else seen
    if id(element) in seen:
        return None
    seen.add(id(element))

    if element.tag.rpartition("}")[2] == tag:
        return element
    for child in element:
        found = _find_descendant(_resolve(child, by_id), tag, by_id, seen)
        if found is not None:
            return found
    return None


def load_examcard(path: str | Path) -> dict[str, dict[str, Any]]:
    """Decode an ExamCard into ``{protocol name: {parameter name: value}}``."""
    root = ET.parse(path).getroot()
    by_id = {e.get("id"): e for e in root.iter() if e.get("id")}

    scans: dict[str, dict[str, Any]] = {}
    for instrument in (
        e for e in root.iter() if e.tag.rpartition("}")[2] == "ECInstrument"
    ):
        scan_set = _resolve(instrument.find("scanSet"), by_id)
        procedure = _find_descendant(scan_set, "ScanProcedure", by_id)
        if procedure is None:
            continue

        name = _resolve(procedure.find("name"), by_id).text
        blob = base64.b64decode(_resolve(procedure.find("parameterData"), by_id).text)
        scans[name] = _decode_blob(blob)

    return scans


# Philips DICOM never records the phase-encoding polarity, so dcm2niix can only
# emit `PhaseEncodingAxis`. Recover the sign from the fat-shift direction:
# every EPI series here reconstructs to NIfTI axcodes ('L','A','S'), so +j points
# anterior. Fat sits 3.4 ppm below water, so it displaces *opposite* to the
# phase-encoding vector (the direction a positive off-resonance displaces, which
# is what BIDS/FSL PhaseEncodingDirection denotes). Hence fat shift A -> "j-".
_FAT_SHIFT_TO_PE = {"A": "j-", "P": "j"}


def _split_pair(text: str) -> tuple[float, float | None]:
    """Parse Philips' ``"1625 / 30"`` info strings; the second field may be absent."""
    head, _, tail = text.partition("/")
    return float(head.strip()), (float(tail.strip()) if tail.strip() else None)


@dataclass(frozen=True)
class ScanSpec:
    """Ground truth for one protocol, as programmed on the scanner."""

    protocol: str
    is_epi: bool
    prep_dir: str
    fat_shift_dir: str
    n_slices: int
    slice_thickness: float
    slice_gap: float
    water_fat_shift: float
    bw_per_pixel_pe: float
    tr_ms: float
    te_ms: float
    flip_angle: float | None
    epi_factor: int | None
    mb_factor: int | None
    sense_p: float | None
    n_dynamics: int | None
    n_dummy_dynamics: int | None
    slice_order: str | None
    acq_matrix_pe: int | None
    recon_matrix_pe: int | None
    # Philips renders TR/TE in the info panel at display precision (e.g. MPRAGE
    # "8.1" for an actual 8.0613 ms), so those two need a loose tolerance.
    tr_display_precision: bool
    te_display_precision: bool

    @property
    def phase_encoding_direction(self) -> str:
        """BIDS PhaseEncodingDirection, valid only for EPI readouts.

        For EPI the water-fat shift runs along the phase-encoding axis. For
        conventional readouts (TSE, TFE) it runs along the *frequency* axis
        instead -- FLAIR here folds over LR yet shifts fat P -- so the mapping
        below would be meaningless there.
        """
        if not self.is_epi:
            raise ValueError(f"{self.protocol}: fat shift is along readout, not PE")
        if self.prep_dir != "AP":
            raise ValueError(f"{self.protocol}: unexpected fold-over {self.prep_dir!r}")
        return _FAT_SHIFT_TO_PE[self.fat_shift_dir]

    @property
    def slice_timing(self) -> list[float]:
        """Per-slice acquisition offsets, in seconds.

        Philips DICOM has no per-slice timing (every slice in a dynamic shares one
        AcquisitionTime), so this is derived from the exam card: a single package
        acquired ascending, with multiband exciting slices `n_slices / mb` apart,
        giving `n_slices / mb` equally spaced excitation groups per TR.
        """
        if self.slice_order != "ASCEND" or self.mb_factor is None:
            raise ValueError(f"{self.protocol}: slice timing not derivable")
        n_groups = self.n_slices // self.mb_factor
        return [
            (s % n_groups) * (self.tr_ms / 1000.0 / n_groups)
            for s in range(self.n_slices)
        ]


def scan_specs(path: str | Path) -> dict[str, ScanSpec]:
    """Load an ExamCard and distill each scan into a `ScanSpec`."""
    specs: dict[str, ScanSpec] = {}

    for protocol, p in load_examcard(path).items():
        tr_ms, te_from_info = _split_pair(p["IF_act_rep_time_echo_time"])
        wfs, bw_pe = _split_pair(p["IF_wf_shift_bw_per_pix_echo1"])

        # EX_ACQ_first_echo_time is the exact TE in ms. Where it is absent, fall
        # back on the info string -- but note that for inversion-recovery scans
        # that string's second field is the TI, not the TE, so it is only safe to
        # use it when the exact parameter is missing (3D TFE).
        te_exact = p.get("EX_ACQ_first_echo_time")
        te_ms = te_exact if te_exact is not None else te_from_info

        multiband = p.get("EX_MB_multiband") == "YES"
        sense = p.get("EX_GEO_sense_enable") == "YES"

        specs[protocol] = ScanSpec(
            protocol=protocol,
            is_epi=p["EX_ACQ_fast_imaging_mode"] == "EPI",
            prep_dir=p["EX_GEO_stacks_prep_dirs"][0],
            fat_shift_dir=p["EX_GEO_stacks_fat_shift_dirs"][0],
            n_slices=p["EX_GEO_stacks_slices"][0],
            slice_thickness=p["EX_GEO_slice_thickness"],
            slice_gap=p.get("EX_GEO_stacks_slice_gaps", [0.0])[0],
            water_fat_shift=wfs,
            bw_per_pixel_pe=bw_pe,
            tr_ms=tr_ms,
            te_ms=te_ms,
            flip_angle=p.get("EX_ACQ_flip_angle"),
            epi_factor=p.get("IF_epi_factor"),
            mb_factor=p["EX_MB_multiband_factor"] if multiband else None,
            sense_p=p["EX_GEO_sense_p_red_factor"] if sense else None,
            n_dynamics=p.get("EX_DYN_nr_scans"),
            n_dummy_dynamics=p.get("EX_DYN_nr_dummy_dynamic_scans"),
            slice_order=p.get("EX_ACQ_slice_order"),
            acq_matrix_pe=_matrix_pe(p.get("IF_meas_matrix_size")),
            recon_matrix_pe=p.get("EX_PROC_recon_resol"),
            tr_display_precision=True,
            te_display_precision=te_exact is None,
        )

    return specs


def _matrix_pe(text: str | None) -> int | None:
    """``"96 x 95"`` -> 95 (the phase-encoding extent)."""
    if not text:
        return None
    return int(text.split("x")[1].strip())


def diffusion_table(
    path: str | Path, protocol: str = "DTI_1000_96"
) -> tuple[np.ndarray, np.ndarray]:
    """The programmed gradient scheme as ``(bvals[n], bvecs[3, n])``.

    The exam card stores this indirectly: ``EX_DIFF_array_{b,x,y,z}`` are lookup
    tables of the distinct weightings and directions, and the per-volume
    ``*_ix_array`` entries index into them. Volume 0 is the embedded b=0.
    """
    p = load_examcard(path)[protocol]
    n = p["EX_DIFF_nr_dti_directions"]

    weightings = np.asarray(p["EX_DIFF_array_b"], dtype=float)
    directions = np.asarray(
        [p["EX_DIFF_array_x"], p["EX_DIFF_array_y"], p["EX_DIFF_array_z"]], dtype=float
    )

    bvals = weightings[np.asarray(p["EX_DIFF_weighting_ix_array"][:n])]
    bvecs = directions[:, np.asarray(p["EX_DIFF_direction_ix_array"][:n])]
    return bvals, bvecs


def _close(actual: float | None, expected: float | None, rtol: float) -> bool:
    if actual is None or expected is None:
        return True
    return abs(actual - expected) <= rtol * max(abs(expected), 1e-9)


def validate_sidecar(spec: ScanSpec, sidecar: dict[str, Any]) -> list[str]:
    """Return a list of human-readable mismatches between dcm2niix and the exam card."""
    checks: list[tuple[str, float | None, float | None, float]] = [
        (
            "RepetitionTime",
            sidecar.get("RepetitionTime"),
            spec.tr_ms / 1000.0,
            0.01 if spec.tr_display_precision else 1e-4,
        ),
        (
            "EchoTime",
            sidecar.get("EchoTime"),
            spec.te_ms / 1000.0,
            0.01 if spec.te_display_precision else 1e-3,
        ),
        ("FlipAngle", sidecar.get("FlipAngle"), spec.flip_angle, 1e-3),
        ("WaterFatShift", sidecar.get("WaterFatShift"), spec.water_fat_shift, 1e-3),
        ("SliceThickness", sidecar.get("SliceThickness"), spec.slice_thickness, 1e-3),
        (
            "SpacingBetweenSlices",
            sidecar.get("SpacingBetweenSlices"),
            spec.slice_thickness + spec.slice_gap,
            1e-3,
        ),
        (
            "ParallelReductionFactorInPlane",
            sidecar.get("ParallelReductionFactorInPlane"),
            spec.sense_p,
            1e-3,
        ),
        (
            "ParallelReductionFactorOutOfPlane",
            sidecar.get("ParallelReductionFactorOutOfPlane"),
            spec.mb_factor,
            1e-9,
        ),
        (
            "AcquisitionMatrixPE",
            sidecar.get("AcquisitionMatrixPE"),
            spec.acq_matrix_pe,
            1e-9,
        ),
        ("ReconMatrixPE", sidecar.get("ReconMatrixPE"), spec.recon_matrix_pe, 1e-9),
    ]
    if spec.is_epi:
        checks.append(
            ("EchoTrainLength", sidecar.get("EchoTrainLength"), spec.epi_factor, 1e-9)
        )

    problems = [
        f"{spec.protocol}: {field} = {actual!r}, exam card says {expected!r}"
        for field, actual, expected, rtol in checks
        if not _close(actual, expected, rtol)
    ]

    axis = (
        sidecar.get("PhaseEncodingAxis")
        or sidecar.get("PhaseEncodingDirection", "")[:1]
    )
    if spec.is_epi and axis and axis != spec.phase_encoding_direction[0]:
        problems.append(
            f"{spec.protocol}: dcm2niix PE axis {axis!r} "
            f"contradicts exam card fold-over {spec.prep_dir!r}"
        )
    return problems
