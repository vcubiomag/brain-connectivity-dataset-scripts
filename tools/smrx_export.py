"""Export CED Spike2 ``.smrx`` (SON64) files to ``.npz``, out-of-band.

Reading SON64 requires CED's closed-source ``sonpy``. Its only macOS wheel is
tagged ``universal2`` but ships an x86_64-only Mach-O, and no pure-Python reader
for the format exists, so ``sonpy`` cannot live in the main (arm64) environment.
This script therefore runs once, under an x86_64 interpreter, and writes plain
``.npz`` files that ``process.py`` consumes. See ``tools/README.md`` to bootstrap.

Each subject's TMS archive holds a Spike2 recording of the input-output curve:
two 2 kHz EMG channels (uV) gated into one ~1 s sweep per stimulus, plus an
EventRise channel carrying the TMS trigger times.

Usage:
    .venv-smrx/bin/python tools/smrx_export.py            # write sourcedata/*/TMS/spike2*.npz
    .venv-smrx/bin/python tools/smrx_export.py --report   # + write qc/tms_reconciliation.tsv
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import sonpy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from convert.tmsdata import N_PULSES, parse_mep_sheet, read_trigno_csv  # noqa: E402

SOURCEDATA = Path("sourcedata")
QC_DIR = Path("qc")

_WAVEFORM_KINDS = (sonpy.DataType.Adc, sonpy.DataType.RealWave)
_EVENT_KINDS = (
    sonpy.DataType.EventRise,
    sonpy.DataType.EventFall,
    sonpy.DataType.EventBoth,
)

# sonpy's ReadWave asserts internally above ~2^21 samples per call, so read in
# chunks and stitch. A read never spans a gap, which is what reveals the sweeps.
_CHUNK = 1 << 20


def _read_run(
    f: sonpy.SonFile, chan: int, start: int, end: int, last: int, divide: int
) -> np.ndarray:
    """Read one contiguous run of samples beginning at tick `start`."""
    parts: list[np.ndarray] = []
    pos = start
    while True:
        samples = np.asarray(f.ReadFloats(chan, _CHUNK, pos, end), dtype=np.float32)
        if samples.size == 0:
            break
        parts.append(samples)
        pos += samples.size * divide
        # A short read means we hit a gap or the end; otherwise keep going only
        # if the very next sample is contiguous with what we just read.
        if samples.size < _CHUNK or pos > last or f.FirstTime(chan, pos, end) != pos:
            break
    return np.concatenate(parts) if parts else np.empty(0, np.float32)


def _read_blocks(f: sonpy.SonFile, chan: int) -> tuple[np.ndarray, np.ndarray]:
    """Read a gated waveform channel as (block_start_ticks, samples[n_blocks, n]).

    Spike2 gates these channels to one sweep per stimulus, so the channel is a
    series of contiguous runs separated by gaps.
    """
    divide = f.ChannelDivide(chan)
    last = f.ChannelMaxTime(chan)
    # `tUpto` is exclusive, so reading the final sweep needs one tick of slack --
    # passing `last` makes sonpy's ReadWave abort the process on an assertion.
    # For the same reason `FirstTime` must never be asked about a tick past `last`.
    end = last + divide

    starts: list[int] = []
    blocks: list[np.ndarray] = []
    pos = 0
    while pos <= last:
        start = f.FirstTime(chan, pos, end)
        if start < 0:
            break
        samples = _read_run(f, chan, start, end, last, divide)
        if samples.size == 0:
            break
        starts.append(start)
        blocks.append(samples)
        pos = start + samples.size * divide

    if not blocks:
        # A declared-but-unrecorded channel; sub-008's second Spike2 file has one.
        return np.empty(0, np.int64), np.empty((0, 0), np.float32)

    widths = {b.size for b in blocks}
    if len(widths) != 1:
        raise ValueError(f"channel {chan}: ragged sweeps {sorted(widths)}")
    return np.asarray(starts, dtype=np.int64), np.stack(blocks)


def export_smrx(path: Path, out: Path) -> dict:
    f = sonpy.SonFile(str(path), True)
    # GetOpenError() hands back a bare int, not the SonError enum it documents.
    if (err := f.GetOpenError()) != int(sonpy.Son_OK):
        raise OSError(f"{path}: {sonpy.GetErrorString(err)}")

    tick = f.GetTimeBase()
    arrays: dict[str, np.ndarray] = {}
    channels: list[dict] = []

    for chan in range(f.MaxChannels()):
        kind = f.ChannelType(chan)
        if kind == sonpy.DataType.Off:
            continue

        info = {
            "channel": chan,
            "kind": str(kind).rsplit(".", 1)[-1],
            "title": f.GetChannelTitle(chan),
            "units": f.GetChannelUnits(chan),
            "max_time_s": f.ChannelMaxTime(chan) * tick,
        }

        if kind in _WAVEFORM_KINDS:
            starts, sweeps = _read_blocks(f, chan)
            info["sampling_frequency"] = 1.0 / (f.ChannelDivide(chan) * tick)
            info["n_sweeps"] = int(sweeps.shape[0])
            info["sweep_samples"] = int(sweeps.shape[1]) if sweeps.size else 0
            arrays[f"ch{chan}_sweeps"] = sweeps
            arrays[f"ch{chan}_sweep_start_s"] = starts * tick
        elif kind in _EVENT_KINDS:
            times = np.asarray(f.ReadEvents(chan, 1 << 20, 0), dtype=np.int64) * tick
            info["n_events"] = int(times.size)
            arrays[f"ch{chan}_event_s"] = times
        elif kind == sonpy.DataType.Marker:
            markers = f.ReadMarkers(chan, 1 << 20, 0)
            info["n_markers"] = len(markers)
            arrays[f"ch{chan}_marker_s"] = (
                np.asarray([m.Tick for m in markers], dtype=np.int64) * tick
            )
        else:
            info["skipped"] = True

        channels.append(info)

    meta = {
        "source": path.name,
        "time_base_s": tick,
        "max_time_s": f.MaxTime() * tick,
        "channels": channels,
    }
    np.savez_compressed(out, meta=json.dumps(meta), **arrays)
    return meta


# --------------------------------------------------------------------------
# Reconciliation report: smrx vs emg.csv vs mep.xlsx
# --------------------------------------------------------------------------


def emg_csv_summary(blob: bytes) -> tuple[float, int]:
    """Duration and count of suprathreshold responses in the Trigno recording."""
    t, x, header = read_trigno_csv(blob)
    fs = header["sampling_frequency"]

    supra = np.flatnonzero(np.abs(x) > 0.5)  # mV; MEPs tower over the noise floor
    n, last = 0, -(10**9)
    for i in supra:
        if i - last > int(0.3 * fs):
            n += 1
        last = i
    return float(header["duration"]), n


def reconcile(subject: Path, npz_paths: list[Path], members: dict[str, bytes]) -> dict:
    row: dict[str, object] = {"participant_id": subject.name}

    if npz_paths:
        d = np.load(npz_paths[0], allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        row["smrx_duration_s"] = round(meta["max_time_s"], 2)
        row["smrx_channels"] = "; ".join(
            f"{c['channel']}:{c['kind']}"
            + (f"@{c['sampling_frequency']:.0f}Hz" if "sampling_frequency" in c else "")
            + (f" '{c['title']}'" if c["title"] else "")
            for c in meta["channels"]
        )
        events = [c for c in meta["channels"] if c["kind"].startswith("Event")]
        if events:
            ev = d[f"ch{events[0]['channel']}_event_s"]
            row["smrx_n_triggers"] = len(ev)
            row["smrx_isi_median_s"] = (
                round(float(np.median(np.diff(ev))), 3) if len(ev) > 1 else "n/a"
            )

    if "emg.csv" in members:
        dur, n = emg_csv_summary(members["emg.csv"])
        row["emg_csv_duration_s"] = round(dur, 1)
        row["emg_csv_n_responses"] = n

    if "mep.xlsx" in members:
        sheet = parse_mep_sheet(members["mep.xlsx"])
        row["mep_xlsx_schema"] = sheet.schema
        row["mep_xlsx_n"] = len(sheet.intensities)
        row["grid_matches_triggers"] = (
            len(sheet.intensities) == row.get("smrx_n_triggers") == N_PULSES
        )

    return row


def tms_members(archive: Path) -> dict[str, bytes]:
    with tarfile.open(archive, "r:*") as tar:
        return {
            m.name: tar.extractfile(m).read()
            for m in tar
            if m.isfile() and not m.name.endswith(".smrx")
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--report", action="store_true", help="also write qc/tms_reconciliation.tsv"
    )
    args = ap.parse_args()

    rows = []
    for subject in sorted(SOURCEDATA.glob("sub-*")):
        archive = subject / "TMS" / "tms.tar.zst"
        if not archive.exists():
            continue

        npz_paths = []
        with (
            tempfile.TemporaryDirectory() as scratch,
            tarfile.open(archive, "r:*") as tar,
        ):
            for member in tar:
                if not member.name.endswith(".smrx"):
                    continue
                tar.extract(member, path=scratch, set_attrs=False)
                out = archive.parent / (Path(member.name).stem + ".npz")
                meta = export_smrx(Path(scratch) / member.name, out)
                npz_paths.append(out)
                print(
                    f"{subject.name}: {member.name} -> {out.name} ({meta['max_time_s']:.1f}s)"
                )

        if args.report:
            rows.append(reconcile(subject, npz_paths, tms_members(archive)))

    if args.report and rows:
        QC_DIR.mkdir(exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        out = QC_DIR / "tms_reconciliation.tsv"
        with out.open("w") as fh:
            fh.write("\t".join(fields) + "\n")
            for r in rows:
                fh.write("\t".join(str(r.get(f, "n/a")) for f in fields) + "\n")
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
