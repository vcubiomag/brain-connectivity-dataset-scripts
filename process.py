"""Build the BIDS release of the VCU multi-modal brain connectivity dataset.

Reads the organised archives under ``sourcedata/`` and writes a validated,
de-identified BIDS tree. Every piece of MRI metadata is cross-checked against the
scanner's exam card (``sourcedata/sub-001/MRI/MA_04MAR2025.ExamCard``) rather than
trusted from dcm2niix, because Philips DICOM omits the phase-encoding polarity.

This script is the driver only: it walks ``sourcedata/`` and calls
``convert.writers`` in the right order. The methods themselves -- what value a
sidecar field gets, how the DWI series is merged, what counts as identifying --
live in ``convert/`` as plain functions with no file I/O, so they can be
imported and re-run ad hoc (in a notebook, at a REPL) without rebuilding the
whole tree. See ``convert/writers.py`` for the line between the two.

Run with:
    pixi run python process.py --out bids --force

Spike2 ``.smrx`` files must be exported first; see ``tools/README.md``.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
)

from convert import physio, writers
from convert.examcard import ScanSpec, diffusion_table, scan_specs

SOURCEDATA_DIR = Path("sourcedata")
EXAMCARD = SOURCEDATA_DIR / "sub-001" / "MRI" / "MA_04MAR2025.ExamCard"

# Withdrawn during quality assurance.
EXCLUDED = {7, 10, 21}

# Bracketing b0 series are merged into the main DWI, so they get no sidecar of
# their own and never appear in the released tree.
PROTOCOL_MAP: dict[str, tuple[str, str]] = {
    "FLAIR": ("FLAIR", "anat"),
    "3D_MPRage_240": ("T1w", "anat"),
    "TOPUP_P_rs": ("dir-PA_epi", "fmap"),
    "TOPUP_A_rs": ("dir-AP_epi", "fmap"),
    "rsfMRI_384": ("task-rest_run-1_bold", "func"),
    "rsfMRI_384_2": ("task-rest_run-2_bold", "func"),
    "TOPUP_A_DTI_1000_96": ("acq-dwi_dir-AP_epi", "fmap"),
    "TOPUP_P_DTI_1000_96": ("acq-dwi_dir-PA_epi", "fmap"),
    "DTI_1000_96": ("dwi", "dwi"),
}


def read_rmt_thresholds(sourcedata: Path) -> dict[str, float | None]:
    """Resting motor threshold (% MSO) per subject, used to express each TMS
    pulse's intensity as %RMT. Absent for subjects without a recorded threshold."""
    with (sourcedata / "subject_rmt.tsv").open() as fh:
        thresholds = {}
        for row in csv.DictReader(fh, delimiter="\t"):
            rmt = row["RMT"].strip()
            subject = f"sub-{int(row['Subject ID']):03d}"
            thresholds[subject] = None if rmt in ("", "NaN", "nan") else float(rmt)
    return thresholds


def subject_number(subject_dir: Path) -> int:
    return int(subject_dir.name.split("-")[1])


def _series_number(archive: Path) -> int:
    return int(archive.name.removesuffix(".tar.zst").split("_")[1])


def process_mri(
    subject_dir: Path, out_root: Path, specs: dict[str, ScanSpec], diffusion_bvals
) -> list[str]:
    subject = subject_dir.name

    # Acquisition order, not lexical: the DWI's PAR/REC fallback borrows readout
    # metadata from its topup pair, which is acquired earlier in the exam.
    archives = sorted(
        (subject_dir / "MRI").glob("series_*.tar.zst"), key=_series_number
    )
    notes: list[str] = []
    for archive in archives:
        notes += writers.convert_series(archive, subject, out_root, specs, PROTOCOL_MAP)

    dwi_dir = out_root / subject / "dwi"
    has_dwi = (dwi_dir / f"{subject}_dwi.nii.gz").exists()
    if has_dwi:
        writers.concatenate_dwi(
            subject, dwi_dir, diffusion_bvals, specs["DTI_1000_96"].tr_ms / 1000
        )
    elif dwi_dir.exists():
        # Bracketing b0 runs without the 96-direction acquisition are not a DWI.
        shutil.rmtree(dwi_dir)
        notes.append(f"{subject}: no diffusion series")

    writers.write_mri_metadata(subject, out_root, specs, has_dwi)
    return notes


def process_physio(subject_dir: Path, out_root: Path) -> list[str]:
    """Convert both rest runs' physiology. Runs before de-identification, which
    removes the AcquisitionTime used to match each run to its recorder log."""
    subject = subject_dir.name
    archive = subject_dir / "MRI" / "SCAN_PHYSLOG.tar.zst"
    if not archive.exists():
        return [f"{subject}: no SCAN_PHYSLOG archive"]

    logs = physio.read_physlogs(archive)
    func = out_root / subject / "func"
    notes = []
    with tempfile.TemporaryDirectory() as scratch:
        for run in (1, 2):
            stem = f"{subject}_task-rest_run-{run}_physio"
            status = writers.write_physio_run(
                logs,
                func / f"{subject}_task-rest_run-{run}_bold.nii.gz",
                func / f"{subject}_task-rest_run-{run}_bold.json",
                func,
                stem,
                Path(scratch),
            )
            if status != "ok":
                notes.append(f"{stem}: {status}")
    return notes


def process_eeg(subject_dir: Path, out_root: Path) -> list[str]:
    archive = subject_dir / "EEG" / "eeg.tar.zst"
    if not archive.exists():
        return [f"{subject_dir.name}: no EEG archive"]
    writers.write_eeg_subject(
        archive, subject_dir.name, out_root / subject_dir.name / "eeg"
    )
    return []


def process_tms(subject_dir: Path, out_root: Path, rmt: float | None) -> dict | None:
    subject = subject_dir.name
    archive = subject_dir / "TMS" / "tms.tar.zst"
    npz = subject_dir / "TMS" / "spike2.npz"
    if not archive.exists():
        return None
    if not npz.exists():
        raise FileNotFoundError(
            f"{subject}: {npz} is missing. Export the Spike2 recordings first "
            f"(see tools/README.md)."
        )
    return writers.write_tms_subject(
        archive, npz, subject, out_root / subject / "tms", rmt
    )


def process_subject(
    subject_dir: Path,
    out_root: Path,
    specs: dict[str, ScanSpec],
    diffusion_bvals,
    rmt: float | None,
) -> tuple[list[str], dict | None]:
    notes = process_mri(subject_dir, out_root, specs, diffusion_bvals)
    notes += process_physio(subject_dir, out_root)
    notes += process_eeg(subject_dir, out_root)
    return notes, process_tms(subject_dir, out_root, rmt)


MIN_LAB_AGREEMENT = 0.999


def _check_mep_agreement(records: list[dict], *, required: bool) -> None:
    """The subjects with a scored mep.xlsx are the ground truth for our scorer."""
    scored = [r for r in records if r["lab_amplitude_agreement"] != "n/a"]
    if not scored:
        if required:
            raise RuntimeError(
                "no subject had a scored mep.xlsx to validate the MEP scorer against"
            )
        return

    failures = [
        f"{r['participant_id']}: {r['lab_amplitude_agreement']}"
        for r in scored
        if float(r["lab_amplitude_agreement"].split("r=")[1].split()[0])
        < MIN_LAB_AGREEMENT
    ]
    if failures:
        raise RuntimeError(
            "MEP scorer disagrees with the study's own amplitudes:\n  "
            + "\n  ".join(failures)
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("bids"))
    ap.add_argument("--force", action="store_true", help="wipe an existing output tree")
    ap.add_argument(
        "--subject", action="append", help="restrict to these subjects (repeatable)"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument(
        "--skip-deface", action="store_true", help="for quick iteration only"
    )
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists; pass --force to rebuild it")

    specs = scan_specs(EXAMCARD)
    diffusion_bvals, _ = diffusion_table(EXAMCARD)
    thresholds = read_rmt_thresholds(SOURCEDATA_DIR)

    subjects = [
        d
        for d in SOURCEDATA_DIR.glob("sub-*")
        if d.is_dir() and subject_number(d) not in EXCLUDED
    ]
    if args.subject:
        subjects = [d for d in subjects if d.name in set(args.subject)]
    subjects.sort(key=subject_number)

    if args.subject:
        # Rebuild only the named subjects; leave the rest of the tree alone.
        for subject_dir in subjects:
            shutil.rmtree(args.out / subject_dir.name, ignore_errors=True)
    elif args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    notes: list[str] = []
    tms_records: list[dict] = []

    with (
        Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
        ) as progress,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        task = progress.add_task("Converting subjects", total=len(subjects))
        futures = [
            pool.submit(
                process_subject,
                d,
                args.out,
                specs,
                diffusion_bvals,
                thresholds.get(d.name),
            )
            for d in subjects
        ]
        for future in futures:
            subject_notes, tms_record = future.result()
            notes += subject_notes
            if tms_record is not None:
                tms_records.append(tms_record)
            progress.advance(task)

        full_run = not args.subject
        _check_mep_agreement(tms_records, required=full_run)

        # Defacing is not idempotent, so a subset run must not revisit the rest.
        roots = [args.out] if full_run else [args.out / d.name for d in subjects]

        if not args.skip_deface:
            deface_task = progress.add_task("Defacing anatomicals", total=len(roots))
            for root in roots:
                writers.deface_anatomicals(root, args.workers)
                progress.advance(deface_task)

        leftovers: list[str] = []
        for root in roots:
            writers.strip_nifti_descriptions(root, args.workers)
            leftovers += writers.scrub_sidecars(root)
        if leftovers:
            raise RuntimeError(
                "possible identifiers survived the scrub:\n  " + "\n  ".join(leftovers)
            )

    for note in notes:
        print(note)


if __name__ == "__main__":
    main()
