"""Merge the bracketing b=0 runs into the 96-direction diffusion acquisition.

The scanner ran DTI as ten standalone b=0 acquisitions bracketing the
96-direction run: b0_1..b0_5, then DTI_1000_96, then b0_6..b0_10. This module is
pure array math; see ``convert/writers.py`` for the file-level driver that
loads/saves the NIfTI, bval, and bvec files.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# The scanner ran DTI as ten standalone b=0 acquisitions bracketing the
# 96-direction run: b0_1..b0_5, then DTI_1000_96, then b0_6..b0_10.
B0_BEFORE_MAIN = 5

B0_THRESHOLD = 50.0  # s/mm^2; anything below this counts as a b=0 volume


@dataclass(frozen=True)
class DwiVolume:
    label: str  # for error messages, e.g. a source filename
    data: np.ndarray  # 3D or 4D
    affine: np.ndarray


@dataclass(frozen=True)
class MergedDwi:
    data: np.ndarray  # 4D float32
    affine: np.ndarray
    bvals: np.ndarray
    bvecs: np.ndarray


def merge_dwi_volumes(
    subject: str,
    main: DwiVolume,
    main_bvals: np.ndarray,
    main_bvecs: np.ndarray,
    before: list[DwiVolume],
    after: list[DwiVolume],
    expected_bvals: np.ndarray,
) -> MergedDwi:
    """Concatenate ``before + [main] + after`` into one 4D series.

    The b=0 runs carry no gradient information, so their bval/bvec entries are
    synthesised.
    """
    reference = main.affine

    if not np.allclose(main_bvals, expected_bvals):
        raise ValueError(
            f"{subject}: bvals disagree with the exam card gradient table "
            f"({main_bvals.size} values, expected {expected_bvals.size})"
        )

    blocks, bvals, bvecs = [], [], []
    for volume in (*before, main, *after):
        data = volume.data
        if data.ndim == 3:
            data = data[..., np.newaxis]

        if not np.allclose(volume.affine, reference, atol=1e-2):
            raise ValueError(
                f"{subject}: {volume.label} affine mismatch, refusing to concatenate"
            )

        if volume is main:
            if main_bvals.size != data.shape[3] or main_bvecs.shape != (
                3,
                data.shape[3],
            ):
                raise ValueError(
                    f"{subject}: bval/bvec {main_bvals.shape}/{main_bvecs.shape} "
                    f"do not match {data.shape[3]} volumes"
                )
            run_bvals, run_bvecs = main_bvals, main_bvecs
        else:
            if data.shape[3] != 1:
                raise ValueError(
                    f"{subject}: {volume.label} has {data.shape[3]} volumes, expected 1"
                )
            run_bvals, run_bvecs = np.zeros(1), np.zeros((3, 1))

        blocks.append(data)
        bvals.append(run_bvals)
        bvecs.append(run_bvecs)

    merged = np.concatenate(blocks, axis=3)
    merged_bvals = np.concatenate(bvals)
    merged_bvecs = np.hstack(bvecs)

    # dcm2niix carries Philips' placeholder (0,0,1) for the b=0 embedded in the
    # 96-direction run, while the bracketing b=0 runs get (0,0,0). Make all b=0
    # volumes agree on the FSL convention rather than ship a mixed file.
    merged_bvecs[:, merged_bvals < B0_THRESHOLD] = 0.0

    return MergedDwi(
        data=merged.astype(np.float32),
        affine=reference,
        bvals=merged_bvals,
        bvecs=merged_bvecs,
    )
