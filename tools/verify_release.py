"""Post-build checks on the released BIDS tree.

Run after `pixi run build`:

    pixi run python tools/verify_release.py bids

Everything here is an assertion about the *output*, independent of the code that
produced it: shapes, gradient tables, phase-encoding polarity (checked against the
images themselves, not the sidecars), and the absence of identifiers.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

B0_THRESHOLD = 50.0

# Anything that could tie the data back to a person, a scanner, or a site visit.
FORBIDDEN = re.compile(
    r"Guilbault|Schandler|203 East Cary|CARIMRI|42376|"
    r"InstitutionAddress|DeviceSerialNumber|StationName|AcquisitionTime",
    re.IGNORECASE,
)


def _fail(problems: list[str], message: str) -> None:
    problems.append(message)


def check_dwi(root: Path, problems: list[str]) -> None:
    for nii in sorted(root.glob("sub-*/dwi/*_dwi.nii.gz")):
        stem = nii.with_name(nii.name.removesuffix(".nii.gz"))
        image = nib.load(nii)
        bvals = np.loadtxt(stem.with_suffix(".bval"), ndmin=1)
        bvecs = np.loadtxt(stem.with_suffix(".bvec"), ndmin=2)
        sidecar = json.loads(stem.with_suffix(".json").read_text())

        n = image.shape[3]
        # 5 leading b=0 runs + the 97-volume 96-direction series + up to 5 trailing.
        if n not in (106, 107):
            _fail(problems, f"{nii.name}: {n} volumes, expected 106 or 107")
        if bvals.size != n or bvecs.shape != (3, n):
            _fail(
                problems,
                f"{nii.name}: bval/bvec {bvals.shape}/{bvecs.shape} vs {n} volumes",
            )
        if int((bvals < B0_THRESHOLD).sum()) != n - 96:
            _fail(
                problems,
                f"{nii.name}: {(bvals < B0_THRESHOLD).sum()} b0s, expected {n - 96}",
            )
        if not np.allclose(bvecs[:, bvals < B0_THRESHOLD], 0):
            _fail(problems, f"{nii.name}: b=0 gradient vectors are not zero")
        if not np.allclose(
            np.linalg.norm(bvecs[:, bvals >= B0_THRESHOLD], axis=0), 1.0, atol=1e-3
        ):
            _fail(problems, f"{nii.name}: diffusion gradient vectors are not unit norm")
        if sidecar["PhaseEncodingDirection"] != "j":
            _fail(problems, f"{nii.name}: PhaseEncodingDirection is not 'j'")
        if nib.aff2axcodes(image.affine) != ("L", "A", "S"):
            _fail(
                problems,
                f"{nii.name}: unexpected orientation {nib.aff2axcodes(image.affine)}",
            )


def _distortion_similarity(b0: np.ndarray, mask: np.ndarray, fieldmap: Path) -> float:
    other = np.asarray(nib.load(fieldmap).dataobj).mean(3)
    return float(np.corrcoef(b0[mask], other[mask])[0, 1])


def check_phase_encoding_against_images(root: Path, problems: list[str]) -> None:
    """The DWI must be distorted like its PA fieldmap, not its AP one.

    This is the bug the exam card exposed: the sidecars can claim anything, so
    compare the images. A b=0 volume and the topup scan acquired with the same
    polarity share their geometric distortion almost exactly.
    """
    for nii in sorted(root.glob("sub-*/dwi/*_dwi.nii.gz")):
        subject = nii.parent.parent.name
        fmap = root / subject / "fmap"
        image = nib.load(nii)
        bvals = np.loadtxt(nii.with_name(f"{subject}_dwi.bval"), ndmin=1)

        b0 = np.stack(
            [
                np.asarray(image.dataobj[..., int(i)])
                for i in np.flatnonzero(bvals < B0_THRESHOLD)
            ]
        ).mean(0)
        mask = b0 > np.percentile(b0, 70)

        ap = _distortion_similarity(
            b0, mask, fmap / f"{subject}_acq-dwi_dir-AP_epi.nii.gz"
        )
        pa = _distortion_similarity(
            b0, mask, fmap / f"{subject}_acq-dwi_dir-PA_epi.nii.gz"
        )
        if pa <= ap:
            _fail(
                problems,
                f"{subject}: DWI resembles the AP fieldmap (r={ap:.3f} > {pa:.3f})",
            )


def check_fieldmap_links(root: Path, problems: list[str]) -> None:
    for sidecar in sorted(root.glob("sub-*/fmap/*_epi.json")):
        data = json.loads(sidecar.read_text())
        expected = "j-" if "dir-AP" in sidecar.name else "j"
        if data["PhaseEncodingDirection"] != expected:
            _fail(problems, f"{sidecar.name}: PhaseEncodingDirection != {expected}")
        if "TotalReadoutTime" not in data:
            _fail(problems, f"{sidecar.name}: missing TotalReadoutTime")

        targets = data.get("IntendedFor", [])
        if not isinstance(targets, list) or not all(
            isinstance(t, str) for t in targets
        ):
            _fail(problems, f"{sidecar.name}: IntendedFor is not a list of BIDS URIs")
            continue
        for target in targets:
            if not target.startswith("bids::"):
                _fail(
                    problems,
                    f"{sidecar.name}: IntendedFor entry {target!r} is not a bids:: URI",
                )
            elif not (root / target.removeprefix("bids::")).exists():
                _fail(
                    problems, f"{sidecar.name}: IntendedFor points at missing {target}"
                )


# The scanner's DICOM export sometimes put a second acquisition in a series folder,
# and dcm2niix will happily convert whichever it sees last. Pin the identity of each
# anatomical from its own contrast parameters rather than trusting the file name.
_ANATOMICAL_SIGNATURES = {
    "T1w": {"RepetitionTime": 0.0080613, "EchoTime": 0.003691, "FlipAngle": 6},
    "FLAIR": {"RepetitionTime": 9.0, "EchoTime": 0.12, "FlipAngle": 90},
}


def check_anatomicals(root: Path, problems: list[str]) -> None:
    for suffix, expected in _ANATOMICAL_SIGNATURES.items():
        for sidecar in sorted(root.glob(f"sub-*/anat/*_{suffix}.json")):
            data = json.loads(sidecar.read_text())
            for field, value in expected.items():
                if not np.isclose(data[field], value, rtol=1e-3):
                    _fail(
                        problems,
                        f"{sidecar.name}: {field}={data[field]}, expected {value}",
                    )

    for anat in sorted(root.glob("sub-*/anat/*.nii.gz")):
        if not anat.name.endswith(
            ("_T1w.nii.gz", "_FLAIR.nii.gz", "_defacemask.nii.gz")
        ):
            _fail(
                problems,
                f"{anat.relative_to(root)}: unexpected anatomical (undefaced?)",
            )


def check_slice_timing(root: Path, problems: list[str]) -> None:
    for sidecar in sorted(root.glob("sub-*/func/*_bold.json")):
        data = json.loads(sidecar.read_text())
        timing = data["SliceTiming"]
        if len(timing) != 45 or len(set(np.round(timing, 6))) != 15:
            _fail(
                problems, f"{sidecar.name}: SliceTiming is not 45 slices in 15 groups"
            )
        if max(timing) >= data["RepetitionTime"]:
            _fail(problems, f"{sidecar.name}: SliceTiming exceeds the TR")
        if data["PhaseEncodingDirection"] != "j-":
            _fail(problems, f"{sidecar.name}: PhaseEncodingDirection is not 'j-'")


def check_no_identifiers(root: Path, problems: list[str]) -> None:
    # Scan machine-generated data and its sidecars, not author-written docs: the
    # README legitimately explains, in prose, why SliceTiming is derived rather
    # than read from the shared DICOM AcquisitionTime.
    scanned = {".json", ".tsv", ".vhdr", ".vmrk", ".bval", ".bvec"}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in scanned:
            continue
        text = path.read_text(errors="ignore")
        if match := FORBIDDEN.search(text):
            _fail(problems, f"{path.relative_to(root)}: contains {match.group(0)!r}")

    for nii in sorted(root.rglob("*.nii.gz")):
        header = nib.load(nii).header
        if header["descrip"].tobytes().strip(b"\0"):
            _fail(problems, f"{nii.relative_to(root)}: NIfTI descrip is not blank")


def check_tms(root: Path, problems: list[str]) -> None:
    for events in sorted(root.glob("sub-*/tms/*_task-iocurve_events.tsv")):
        rows = events.read_text().strip().splitlines()
        header = rows[0].split("\t")
        if "mep_amplitude_uv" not in header:
            _fail(problems, f"{events.name}: no mep_amplitude_uv column")
        if "mep_amplitude_uv_lab" in header:
            i, j = (
                header.index("mep_amplitude_uv"),
                header.index("mep_amplitude_uv_lab"),
            )
            measured = np.array([float(r.split("\t")[i]) for r in rows[1:]])
            lab = np.array([float(r.split("\t")[j]) for r in rows[1:]])
            r = float(np.corrcoef(measured, lab)[0, 1])
            if r < 0.999:
                _fail(
                    problems,
                    f"{events.name}: MEP scorer disagrees with the lab (r={r:.4f})",
                )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="?", default=Path("bids"))
    args = ap.parse_args()

    checks = [
        ("DWI shape and gradients", check_dwi),
        ("phase encoding vs the images", check_phase_encoding_against_images),
        ("fieldmap metadata and links", check_fieldmap_links),
        ("anatomical identity", check_anatomicals),
        ("slice timing", check_slice_timing),
        ("no identifiers", check_no_identifiers),
        ("TMS MEP agreement", check_tms),
    ]

    problems: list[str] = []
    for name, check in checks:
        before = len(problems)
        check(args.root, problems)
        status = (
            "ok" if len(problems) == before else f"{len(problems) - before} problem(s)"
        )
        print(f"  {name:32s} {status}")

    if problems:
        print("\nFAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
