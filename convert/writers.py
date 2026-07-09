"""Every place this pipeline touches disk or shells out to an external tool.

``dwi.py``, ``metadata.py``, ``scrub_pii.py``, ``eeg.py``, ``physio.py``,
``tms.py``, ``tmsdata.py``, and ``examcard.py`` are the methods: pure functions
from data in memory to the BIDS values they compute. This module is the
imperative shell around them -- the only place that reads or writes a path,
runs ``dcm2niix``/``pydeface``, or drives ``scanphyslog2bids``. Import the pure
modules directly to inspect or re-derive a result ad hoc; call the functions
here when you actually want files on disk.
"""

from __future__ import annotations

import fnmatch
import gzip
import io
import json
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, cast

import mne
import nibabel as nib
import numpy as np
from nibabel.nifti1 import Nifti1Image
from scanphyslog2bids.core import PhilipsPhysioLog

from convert import (
    dwi,
    eeg,
    examcard,
    metadata,
    physio,
    scrub_pii,
    tms,
    tmsdata,
)
from convert.examcard import ScanSpec


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def write_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"{path}: no rows to write")
    fields = list(rows[0])
    lines = ["\t".join(fields)]
    lines += ["\t".join(str(row[f]) for f in fields) for row in rows]
    path.write_text("\n".join(lines) + "\n")


def write_gzipped_tsv(path: Path, table: np.ndarray, columns: list[str]) -> None:
    with gzip.GzipFile(path, mode="wb", mtime=0) as fh:
        np.savetxt(
            fh,
            table,
            delimiter="\t",
            header="\t".join(columns),
            comments="",
            fmt="%.6g",
        )


def _update_json(path: Path, data: dict, fields: dict) -> None:
    data.update(fields)
    write_json(path, data)


def _par_protocol(line: bytes) -> str | None:
    """Extract the protocol name from a ``.PAR`` header line, if present."""
    if b"Protocol name" not in line:
        return None
    _, _, value = line.partition(b":")
    return value.decode("utf-8", errors="ignore").strip()


# DICOM tag (0008,103E) SeriesDescription, explicit VR little endian.
_SERIES_DESCRIPTION_TAG = b"\x08\x00\x3e\x10LO"


def _series_description(path: Path) -> str | None:
    """Read SeriesDescription without pulling in a DICOM library.

    Only the first few kilobytes are touched; group 0008 sits near the front of
    every image these scanners produced.
    """
    with path.open("rb") as fh:
        head = fh.read(4096)
    at = head.find(_SERIES_DESCRIPTION_TAG)
    if at < 0:
        return None
    start = at + len(_SERIES_DESCRIPTION_TAG) + 2
    length = int.from_bytes(head[start - 2 : start], "little")
    return head[start : start + length].decode("latin1").strip()


class SeriesSource(NamedTuple):
    protocol: str
    path: Path  # a DICOM directory, or a .PAR file when falling back
    from_parrec: bool
    notes: list[str]


IGNORED_PROTOCOLS = {"SURVEY"}


def _select_matching_images(dicom_dir: Path, protocol: str) -> list[str]:
    """Delete images belonging to some other series that share this folder.

    The scanner's DICOM export is not always clean: sub-024's MPRAGE folder also
    holds the FLAIR, its tenth b=0 folder also holds the ninth, and sub-030's
    sixth b=0 folder also holds all 6402 images of the 96-direction DTI (spread
    across nested `DICOM/0000000N/` subdirectories). Converting a folder wholesale
    lets the wrong series silently overwrite the right one.
    """
    dropped: dict[str, int] = {}
    for image in sorted(dicom_dir.rglob("IM_*")):
        description = _series_description(image)
        if description is not None and description != protocol:
            dropped[description] = dropped.get(description, 0) + 1
            image.unlink()

    if not any(dicom_dir.rglob("IM_*")):
        raise RuntimeError(f"{dicom_dir}: no images left for protocol {protocol!r}")
    if not dropped:
        return []
    summary = ", ".join(f"{n} x {name}" for name, n in sorted(dropped.items()))
    return [
        f"{protocol}: discarded foreign images sharing the DICOM folder ({summary})"
    ]


def _extract_series(archive: Path, scratch: Path) -> SeriesSource | None:
    """Stream one series archive, reading its protocol and unpacking its images.

    Yields the DICOM directory, or -- when the scanner's DICOM export failed and
    left behind only a non-image placeholder -- the ``.PAR``/``.REC`` pair, which
    dcm2niix reads just as well. sub-026's 96-direction DTI is the only series in
    the cohort that needs the fallback; its REC holds all 97 volumes intact.

    The ``.PAR`` precedes the ``DICOM/`` members in the tar, so a single pass
    suffices -- worth caring about, since the resting-state archives are ~340 MB.
    """
    protocol: str | None = None
    par: Path | None = None
    dicom_dir: Path | None = None
    dicom_images = 0

    with tarfile.open(archive, "r|*") as tar:
        for member in tar:
            if not member.isfile():
                continue
            if fnmatch.fnmatch(member.name, "*.PAR"):
                tar.extract(member, path=scratch, set_attrs=False)
                par = scratch / member.name
                for line in par.read_bytes().splitlines():
                    if (found := _par_protocol(line)) is not None:
                        protocol = found
                        break
                if protocol in IGNORED_PROTOCOLS:
                    return None
            elif fnmatch.fnmatch(member.name, "*.REC"):
                tar.extract(member, path=scratch, set_attrs=False)
            elif Path(member.name).parts[1:2] == ("DICOM",):
                tar.extract(member, path=scratch, set_attrs=False)
                dicom_dir = scratch / Path(member.name).parts[0] / "DICOM"
                dicom_images += Path(member.name).name.startswith("IM_")

    if protocol is None and dicom_images and dicom_dir is not None:
        # sub-029's tenth b=0 series shipped without a .PAR; fall back to the DICOM
        # SeriesDescription. dcm2niix converts the images either way.
        first_image = next(iter(sorted(dicom_dir.rglob("IM_*"))), None)
        protocol = _series_description(first_image) if first_image else None
        if protocol in IGNORED_PROTOCOLS:
            return None
    if protocol is None:
        raise RuntimeError(f"{archive}: no protocol name in .PAR or DICOM headers")

    if dicom_images and dicom_dir is not None:
        notes = _select_matching_images(dicom_dir, protocol)
        return SeriesSource(protocol, dicom_dir, from_parrec=False, notes=notes)
    if par is not None:
        # A failed DICOM export leaves only a non-image placeholder.
        return SeriesSource(
            protocol,
            par,
            from_parrec=True,
            notes=[f"{protocol}: DICOM export was empty, reconstructed from PAR/REC"],
        )
    raise RuntimeError(
        f"{archive}: protocol {protocol!r} has neither DICOM images nor a PAR"
    )


def run_dcm2niix(source: Path, out_dir: Path, stem: str, *, sidecar: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
            "dcm2niix",
            "-b",
            "y" if sidecar else "n",
            "-ba",
            "y",  # strip patient identifiers from the sidecar
            "-m",
            "y",  # merge 2D slices into one volume
            "-i",
            "y",  # ignore derived / localiser images
            "-z",
            "y",
            # Deliberately not `-w 1`: overwriting on a name clash would let a
            # second series in the same folder silently replace the first. Let
            # dcm2niix suffix the duplicate instead, so the check below catches it.
            "-w",
            "2",
            "-f",
            stem,
            "-o",
            str(out_dir),
            str(source),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"dcm2niix failed for {stem}:\n{result.stdout}\n{result.stderr}"
        )

    produced = sorted(out_dir.glob(f"{stem}*.nii.gz"))
    if produced != [out_dir / f"{stem}.nii.gz"]:
        # dcm2niix disambiguates multiple outputs by appending a letter (`_T1wa`).
        # That means one source yielded more than the single volume we expect,
        # which we would otherwise ship unnoticed and undefaced.
        raise RuntimeError(
            f"dcm2niix produced {[p.name for p in produced]} for {stem}, expected exactly one"
        )


def convert_series(
    archive: Path,
    subject: str,
    out_root: Path,
    specs: dict[str, ScanSpec],
    protocol_map: dict[str, tuple[str, str]],
) -> list[str]:
    """Convert one series. Returns any notes about the conversion (e.g. discarded
    images, a PAR/REC fallback)."""
    with tempfile.TemporaryDirectory() as tmp:
        source = _extract_series(archive, Path(tmp))
        if source is None:
            return []

        if source.protocol.startswith("DTI_1000_b0_"):
            name, category, sidecar = source.protocol, "dwi", False
        elif source.protocol in protocol_map:
            name, category = protocol_map[source.protocol]
            sidecar = True
        else:
            raise RuntimeError(f"{archive}: unrecognised protocol {source.protocol!r}")

        out_dir = out_root / subject / category
        run_dcm2niix(source.path, out_dir, f"{subject}_{name}", sidecar=sidecar)

    notes = [f"{subject}: {note}" for note in source.notes]
    if not sidecar:
        return notes

    path = out_dir / f"{subject}_{name}.json"
    if source.from_parrec:
        donor_path = out_root / subject / "fmap" / f"{subject}_acq-dwi_dir-PA_epi.json"
        rebuilt = metadata.rebuild_parrec_sidecar(
            json.loads(path.read_text()),
            json.loads(donor_path.read_text()),
            specs[source.protocol],
        )
        write_json(path, rebuilt)

    problems = examcard.validate_sidecar(
        specs[source.protocol], json.loads(path.read_text())
    )
    if problems:
        raise RuntimeError(f"{subject}: exam-card mismatch\n  " + "\n  ".join(problems))
    return notes


def _b0_index(path: Path) -> int:
    return int(path.name.removesuffix(".nii.gz").rsplit("_", 1)[1])


def _load_nifti(path: Path) -> Nifti1Image:
    return cast(Nifti1Image, nib.load(path))


def concatenate_dwi(
    subject: str, dwi_dir: Path, expected_bvals: np.ndarray, tr_s: float
) -> None:
    """Merge the bracketing b=0 runs into the 96-direction acquisition on disk.

    Intermediate files are removed, making this safe to re-run.
    """
    stem = dwi_dir / f"{subject}_dwi"
    main_nii = stem.with_suffix(".nii.gz")

    b0_runs = sorted(dwi_dir.glob(f"{subject}_DTI_1000_b0_*.nii.gz"), key=_b0_index)
    if not b0_runs:
        raise FileNotFoundError(f"{subject}: no b0 runs under {dwi_dir}")

    before = [p for p in b0_runs if _b0_index(p) <= dwi.B0_BEFORE_MAIN]
    after = [p for p in b0_runs if _b0_index(p) > dwi.B0_BEFORE_MAIN]

    def _volume(path: Path, image: Nifti1Image | None = None) -> dwi.DwiVolume:
        image = image if image is not None else _load_nifti(path)
        return dwi.DwiVolume(
            label=path.name, data=image.get_fdata(dtype=np.float32), affine=image.affine
        )

    main_img = _load_nifti(main_nii)
    main_volume = _volume(main_nii, main_img)
    main_bvals = np.loadtxt(stem.with_suffix(".bval"), ndmin=1)
    main_bvecs = np.loadtxt(stem.with_suffix(".bvec"), ndmin=2)

    merged = dwi.merge_dwi_volumes(
        subject,
        main_volume,
        main_bvals,
        main_bvecs,
        [_volume(p) for p in before],
        [_volume(p) for p in after],
        expected_bvals,
    )

    # Start from the source header so the spatial units, slice ordering and other
    # scanner-provided fields survive the concatenation.
    header = main_img.header.copy()
    header.set_data_dtype(np.float32)
    # dcm2niix leaves the inter-volume spacing at 0 when it reads sub-026 from
    # PAR/REC; set it to the diffusion TR so every subject's 4th pixdim matches.
    zooms = header.get_zooms()
    if len(zooms) == 4 and zooms[3] == 0:
        header.set_zooms((*zooms[:3], tr_s))
    out = nib.Nifti1Image(merged.data, merged.affine, header)
    out.set_qform(merged.affine, code=2)
    out.set_sform(merged.affine, code=2)
    out.to_filename(main_nii)

    np.savetxt(stem.with_suffix(".bval"), merged.bvals[np.newaxis], fmt="%g")
    np.savetxt(stem.with_suffix(".bvec"), merged.bvecs, fmt="%.6f")

    for run in b0_runs:
        run.unlink()


def write_mri_metadata(
    subject: str, out_root: Path, specs: dict[str, ScanSpec], has_dwi: bool
) -> None:
    """Set the fields dcm2niix cannot know, above all the phase-encoding polarity."""
    subject_dir = out_root / subject

    bold_targets = [
        f"bids::{subject}/func/{subject}_task-rest_run-{run}_bold.nii.gz"
        for run in (1, 2)
    ]

    for run, protocol in ((1, "rsfMRI_384"), (2, "rsfMRI_384_2")):
        path = subject_dir / "func" / f"{subject}_task-rest_run-{run}_bold.json"
        sidecar = json.loads(path.read_text())
        _update_json(path, sidecar, metadata.bold_metadata(specs[protocol], sidecar))

    for name, protocol in (
        ("dir-AP_epi", "TOPUP_A_rs"),
        ("dir-PA_epi", "TOPUP_P_rs"),
    ):
        path = subject_dir / "fmap" / f"{subject}_{name}.json"
        sidecar = json.loads(path.read_text())
        _update_json(
            path,
            sidecar,
            metadata.rest_fmap_metadata(specs[protocol], sidecar, bold_targets),
        )

    for name, protocol in (
        ("acq-dwi_dir-AP_epi", "TOPUP_A_DTI_1000_96"),
        ("acq-dwi_dir-PA_epi", "TOPUP_P_DTI_1000_96"),
    ):
        path = subject_dir / "fmap" / f"{subject}_{name}.json"
        sidecar = json.loads(path.read_text())
        _update_json(
            path,
            sidecar,
            metadata.dwi_fmap_metadata(specs[protocol], sidecar, subject, has_dwi),
        )

    if has_dwi:
        path = subject_dir / "dwi" / f"{subject}_dwi.json"
        sidecar = json.loads(path.read_text())
        _update_json(
            path, sidecar, metadata.dwi_metadata(specs["DTI_1000_96"], sidecar)
        )


def write_eeg_subject(archive: Path, subject: str, out_dir: Path) -> list[str]:
    """Write every task in one subject's EEG archive. Returns the tasks converted."""
    members = eeg.read_archive(archive)
    tasks = eeg.tasks_in_archive(members)
    if not tasks:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        meta = members[f"task-{task}_eeg.meta"].decode("latin1")
        try:
            sampling_frequency = eeg.parse_sampling_frequency(meta)
        except ValueError:
            raise ValueError(
                f"{archive}: task-{task} has no SamplingFrequency"
            ) from None

        # Published at the native rate. sub-008's rest run was recorded at 2000 Hz
        # rather than 500 Hz; resampling it would silently alter raw data.
        raw = eeg.read_asc(members[f"task-{task}_eeg.asc"], sampling_frequency)

        stem = f"{subject}_task-{task}_eeg"
        mne.export.export_raw(
            out_dir / f"{stem}.vhdr",
            raw,
            fmt="brainvision",
            overwrite=True,
            verbose="ERROR",
        )
        write_json(out_dir / f"{stem}.json", eeg.eeg_sidecar(raw, task))
        write_tsv(
            out_dir / f"{subject}_task-{task}_channels.tsv", eeg.channels_table(raw)
        )

    # One cap, one montage: the coordinate system does not vary across tasks, so
    # these carry no task entity.
    write_tsv(out_dir / f"{subject}_electrodes.tsv", eeg.electrode_positions(raw))
    write_json(out_dir / f"{subject}_coordsystem.json", eeg.coordsystem_sidecar())
    return tasks


def _strip_gzip_metadata(path: Path) -> None:
    """Strip the mtime and filename the gzip header would otherwise carry."""
    payload = gzip.decompress(path.read_bytes())
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        gz.write(payload)
    path.write_bytes(buffer.getvalue())


def write_physio_run(
    logs: list[physio.PhysioLog],
    bold_nii: Path,
    bold_json: Path,
    out_dir: Path,
    stem: str,
    scratch: Path,
) -> str:
    """Write ``<stem>.tsv.gz`` and ``<stem>.json`` next to the BOLD run."""
    sidecar = json.loads(bold_json.read_text())
    tr = sidecar["RepetitionTime"]
    n_dyns = int(nib.load(bold_nii).header["dim"][4])

    log = physio.match_log(logs, physio.acquisition_seconds(sidecar))
    if log is None:
        return "no log within the recorder lead window"

    body = (
        physio.normalise_psa_log(log.body)
        if log.family.lower() == "scanpsalog"
        else log.body
    )
    if not physio.is_log_long_enough(body, n_dyns, tr):
        return f"{log.family}{log.timestamp:%Y%m%d%H%M%S} is too short to cover the run"

    # PhilipsPhysioLog names its outputs after the input file's stem.
    source = scratch / f"{stem}.log"
    source.write_bytes(body)

    recording = PhilipsPhysioLog(
        f=str(source), tr=tr, n_dyns=n_dyns, sf=physio.SAMPLING_FREQUENCY
    )
    recording.load()
    recording.align(trigger_method=physio.TRIGGER_METHOD)
    recording.to_bids(out_dir=str(out_dir))

    _strip_gzip_metadata(out_dir / f"{stem}.tsv.gz")
    sidecar_path = out_dir / f"{stem}.json"
    write_json(
        sidecar_path,
        physio.physio_sidecar(json.loads(sidecar_path.read_text()), task="rest"),
    )

    found = int(np.asarray(recording.real_triggers).size)
    if found != n_dyns:
        return f"aligned {found} triggers, expected {n_dyns} (from {log.family})"
    return "ok" if log.family == "SCANPHYSLOG" else f"ok, recovered from {log.family}"


def _write_threshold_block(blob: bytes, subject: str, out_dir: Path) -> None:
    time, emg_mv, header = tmsdata.read_trigno_csv(blob)
    write_gzipped_tsv(
        out_dir / f"{subject}_task-threshold_emg.tsv.gz",
        tms.threshold_table(time, emg_mv),
        columns=["time", "emg_1"],
    )
    write_json(
        out_dir / f"{subject}_task-threshold_emg.json", tms.threshold_sidecar(header)
    )


def write_tms_subject(
    archive: Path, npz: Path, subject: str, out_dir: Path, rmt: float | None
) -> dict:
    """Write one subject's ``tms/`` directory. Returns a summary record, used to
    validate the MEP scorer against the lab's amplitudes."""
    recording = tmsdata.load_spike2(npz)
    members = tmsdata.read_tms_archive(archive)
    sheet = (
        tmsdata.parse_mep_sheet(members["mep.xlsx"]) if "mep.xlsx" in members else None
    )
    result = tms.analyze_subject(recording, sheet)

    out_dir.mkdir(parents=True, exist_ok=True)

    times = tms.sweep_times(recording)
    channels = tmsdata.read_waveform_channels(npz)
    write_gzipped_tsv(
        out_dir / f"{subject}_task-iocurve_emg.tsv.gz",
        tms.emg_table(times, channels),
        columns=["time", *(f"emg_{i + 1}" for i in range(len(channels)))],
    )
    write_json(
        out_dir / f"{subject}_task-iocurve_emg.json",
        tms.emg_sidecar(recording, len(channels)),
    )

    write_tsv(
        out_dir / f"{subject}_task-iocurve_events.tsv",
        tms.events_table(
            recording.triggers,
            result.amplitudes,
            result.intensities,
            result.lab_amplitudes,
            rmt,
        ),
    )
    write_json(
        out_dir / f"{subject}_task-iocurve_events.json",
        tms.events_sidecar(
            result.intensities is not None,
            result.lab_amplitudes is not None,
            result.reason,
        ),
    )

    write_json(
        out_dir / f"{subject}_task-iocurve_coilplacement.json", tms.coilplacement(rmt)
    )

    if "emg.csv" in members:
        _write_threshold_block(members["emg.csv"], subject, out_dir)

    return tms.qc_record(subject, result)


def scrub_sidecars(root: Path) -> list[str]:
    """Strip identifying keys from every sidecar. Returns any suspicious leftovers."""
    leftovers: list[str] = []
    for path in sorted(root.rglob("*.json")):
        data = json.loads(path.read_text())
        cleaned = scrub_pii.scrub(data)
        if cleaned != data:
            write_json(path, cleaned)
        leftovers += [
            f"{path.relative_to(root)}: {key}"
            for key in scrub_pii.suspicious_keys(cleaned)
        ]
    return leftovers


def _blank_header(path: Path) -> bool:
    payload = gzip.decompress(path.read_bytes())
    try:
        patched = scrub_pii.blank_nifti_header(payload)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    if patched is None:
        return False

    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as gz:
        gz.write(patched)
    path.write_bytes(buffer.getvalue())
    return True


def strip_nifti_descriptions(root: Path, workers: int) -> int:
    images = sorted(root.rglob("*.nii.gz"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(_blank_header, images))


DEFACE_SUFFIXES = ("_T1w.nii.gz", "_FLAIR.nii.gz")


def deface(image: Path) -> None:
    """Deface an anatomical image in place and save its mask alongside.

    The mask lands as ``sub-XXX_..._mod-<suffix>_defacemask.nii.gz`` (BIDS), so
    users can see what was removed and re-apply it to derived images.
    """
    suffix = next(s for s in DEFACE_SUFFIXES if image.name.endswith(s))
    modality = suffix.removeprefix("_").removesuffix(".nii.gz")
    stem = image.name.removesuffix(".nii.gz")
    # pydeface derives these two names from the input and writes them beside it.
    produced_mask = image.with_name(f"{stem}_pydeface_mask.nii.gz")
    transform = image.with_name(f"{stem}_pydeface.mat")
    mask = image.with_name(
        image.name.removesuffix(suffix) + f"_mod-{modality}_defacemask.nii.gz"
    )

    with tempfile.TemporaryDirectory() as scratch:
        defaced = Path(scratch) / image.name
        result = subprocess.run(
            [
                "pydeface",
                "--force",
                "--nocleanup",
                "--outfile",
                str(defaced),
                str(image),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 or not defaced.exists() or not produced_mask.exists():
            raise RuntimeError(
                f"pydeface failed for {image.name}:\n{result.stdout}\n{result.stderr}"
            )
        transform.unlink(missing_ok=True)
        produced_mask.replace(mask)
        mask.chmod(0o644)
        defaced.replace(image)


def deface_anatomicals(root: Path, workers: int) -> int:
    targets = [
        p
        for p in sorted(root.rglob("*.nii.gz"))
        if p.parent.name == "anat" and p.name.endswith(DEFACE_SUFFIXES)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(deface, targets))
    return len(targets)
