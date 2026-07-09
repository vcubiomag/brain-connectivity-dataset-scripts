"""Read Philips scanner physiology logs and match them to a BOLD run.

Each session's ``SCAN_PHYSLOG`` archive holds one log per scan, in two families:

``SCANPHYSLOG<timestamp>.log``
    The standard Philips physlog.

``ScanPsaLog<timestamp>.log``
    The same recording with an extra ``vsc`` column, preceded by a short prescan
    block and a bare ``#`` divider. Verified on sub-001, which has both families:
    the post-divider ``ppu``/``resp`` samples are bit-identical to the matching
    SCANPHYSLOG's, merely starting ~60 s later. Two subjects have only this
    family, so it is normalised back into SCANPHYSLOG form rather than discarded.

Nothing here writes to disk; see ``convert/writers.py`` for the driver that
calls out to ``scanphyslog2bids`` and writes the ``_physio`` files.
"""

from __future__ import annotations

import datetime as dt
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

# Verified from the gradient period by autocorrelation (806 samples per 1.625 s TR
# = 496 Hz): the Philips wireless physiology recorder, not the 500 Hz wired default.
SAMPLING_FREQUENCY = 496

# gradient_log fails on this protocol -- the multiband EPI gradient is not a single
# thresholdable blip per TR -- and the volume markers live in the mark2 column the
# tool does not read. Evenly spacing triggers between the scan bounds is what's left.
TRIGGER_METHOD = "interpolate"

# The recorder opens a minute or two before the first volume of the scan it belongs to.
MAX_RECORDER_LEAD_S = 600.0

# A log missing more than a tenth of its expected samples cannot cover the run.
MIN_SAMPLE_FRACTION = 0.9

_LOG_NAME = re.compile(r"(SCANPHYSLOG|ScanPsaLog)(\d{14})\.log$", re.IGNORECASE)

_SCANPHYSLOG_HEADER = (
    "## Physlog file version = 2\r\n"
    "## Reconstructed from ScanPsaLog by process.py\r\n"
    "# v1raw v2raw  v1 v2  ppu resp  gx gy gz mark mark2\r\n"
)

# Column layout of a SCANPHYSLOG data row.
_PSA_VSC_COLUMN = 6


@dataclass(frozen=True)
class PhysioLog:
    family: str
    timestamp: dt.datetime
    body: bytes


def read_physlogs(archive: Path) -> list[PhysioLog]:
    logs: list[PhysioLog] = []
    with tarfile.open(archive, "r:*") as tar:
        for member in tar:
            match = _LOG_NAME.search(member.name)
            if not member.isfile() or match is None:
                continue
            logs.append(
                PhysioLog(
                    family=match.group(1),
                    timestamp=dt.datetime.strptime(match.group(2), "%Y%m%d%H%M%S"),
                    body=tar.extractfile(member).read(),
                )
            )
    return logs


def normalise_psa_log(body: bytes) -> bytes:
    """Rewrite a ScanPsaLog as a SCANPHYSLOG: drop the prescan block and ``vsc``.

    The '0010' scan-start marker is the last row of the prescan block, so the
    rewritten log begins exactly where the scan does. PhilipsPhysioLog then finds
    no start marker and falls back to index 0 -- which is the right answer here,
    and yields triggers identical to those from the paired SCANPHYSLOG.
    """
    text = body.decode("latin1")
    _, divider, tail = text.partition("\r\n#\r\n")
    if not divider:
        raise ValueError("ScanPsaLog has no '#' divider before the scan block")

    rows = []
    for line in tail.splitlines():
        fields = line.split()
        if len(fields) != 12:
            continue
        del fields[_PSA_VSC_COLUMN]
        rows.append(" ".join(fields))

    return (_SCANPHYSLOG_HEADER + "\r\n".join(rows) + "\r\n").encode("latin1")


def acquisition_seconds(sidecar: dict) -> float:
    hours, minutes, seconds = sidecar["AcquisitionTime"].split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def recorder_lead(log: PhysioLog, acquisition_seconds: float) -> float:
    opened = (
        log.timestamp.hour * 3600 + log.timestamp.minute * 60 + log.timestamp.second
    )
    lead = acquisition_seconds - opened
    return lead + 86400.0 if lead < 0 else lead  # the session crossed midnight


def match_log(logs: list[PhysioLog], acquisition_seconds: float) -> PhysioLog | None:
    """The log whose recorder opened most recently before the run's first volume.

    Where both families cover a run, take the SCANPHYSLOG: its recorder opens about
    a minute earlier, so it carries more pre-scan physiology. The ScanPsaLog holds
    the same samples but starts later, and picking by lead alone would silently
    prefer it and throw that minute away.
    """
    candidates = [
        log
        for log in logs
        if recorder_lead(log, acquisition_seconds) <= MAX_RECORDER_LEAD_S
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda log: (
            log.family.lower() != "scanphyslog",
            recorder_lead(log, acquisition_seconds),
        ),
    )


def is_log_long_enough(body: bytes, n_dyns: int, tr: float) -> bool:
    return body.count(b"\n") >= n_dyns * tr * SAMPLING_FREQUENCY * MIN_SAMPLE_FRACTION


def physio_sidecar(existing: dict, task: str) -> dict:
    info = dict(existing)
    info.update(
        TaskName=task,
        PhysioType="generic",
        Manufacturer="Philips",
        StartTimeUnits="s",
        cardiac={
            "Description": "Pulse oximeter (PPU) signal from the scanner physiology recorder",
            "Units": "arbitrary",
        },
        respiratory={
            "Description": "Respiratory belt (bellows) signal from the scanner physiology recorder",
            "Units": "arbitrary",
        },
    )
    return info
