"""Checks on the ExamCard decoder, run with `pixi run python -m pytest test_examcard.py`.

These pin down the facts the conversion depends on: the phase-encoding polarity it
derives, the diffusion scheme it validates against, and the slice timing it writes.
"""

from __future__ import annotations

import numpy as np
import pytest

from convert.examcard import diffusion_table, load_examcard, scan_specs

EXAMCARD = "sourcedata/sub-001/MRI/MA_04MAR2025.ExamCard"


@pytest.fixture(scope="module")
def specs():
    return scan_specs(EXAMCARD)


def test_decodes_every_scan(specs):
    assert len(specs) == 20
    assert set(specs) >= {
        "SURVEY",
        "FLAIR",
        "3D_MPRage_240",
        "rsfMRI_384",
        "DTI_1000_96",
    }


@pytest.mark.parametrize(
    ("protocol", "expected"),
    [
        ("rsfMRI_384", "j-"),
        ("rsfMRI_384_2", "j-"),
        ("TOPUP_A_rs", "j-"),
        ("TOPUP_P_rs", "j"),
        ("TOPUP_A_DTI_1000_96", "j-"),
        ("TOPUP_P_DTI_1000_96", "j"),
        # The diffusion series shares its polarity with the *PA* topup, not the AP
        # one. Earlier pipelines hardcoded "j-" here and unwarped the DWI backwards.
        ("DTI_1000_96", "j"),
    ],
)
def test_phase_encoding_direction(specs, protocol, expected):
    assert specs[protocol].phase_encoding_direction == expected


def test_non_epi_has_no_phase_encoding_direction(specs):
    # FLAIR folds over LR but shifts fat P, because for a TSE readout the water-fat
    # shift runs along the frequency axis rather than the phase-encoding one.
    assert specs["FLAIR"].prep_dir == "LR"
    assert specs["FLAIR"].fat_shift_dir == "P"
    with pytest.raises(ValueError, match="fat shift is along readout"):
        _ = specs["FLAIR"].phase_encoding_direction


def test_rest_geometry(specs):
    rest = specs["rsfMRI_384"]
    assert (rest.tr_ms, rest.te_ms) == (1625.0, 30.0)
    assert (rest.n_slices, rest.mb_factor, rest.sense_p) == (45, 3, 1.5)
    assert (rest.n_dynamics, rest.n_dummy_dynamics) == (384, 12)


def test_slice_timing(specs):
    timing = specs["rsfMRI_384"].slice_timing
    assert len(timing) == 45
    # 45 slices / multiband 3 == 15 excitation groups, evenly spaced across the TR.
    assert len(set(np.round(timing, 6))) == 15
    assert timing[0] == 0.0
    assert timing[0] == timing[15] == timing[30]
    assert max(timing) == pytest.approx(1.625 * 14 / 15)


def test_diffusion_scheme():
    bvals, bvecs = diffusion_table(EXAMCARD)
    assert bvals.shape == (97,)
    assert bvecs.shape == (3, 97)
    # One embedded b=0 followed by 96 unit-norm directions at b=1000.
    assert bvals[0] == 0
    assert np.all(bvals[1:] == 1000)
    assert np.allclose(np.linalg.norm(bvecs[:, 1:], axis=0), 1.0)

    scheme = load_examcard(EXAMCARD)["DTI_1000_96"]["EX_DIFF_dti_scheme_name"]
    assert scheme == "Uniform_96 (97, 1000)"


def test_readout_time_matches_bandwidth(specs):
    """The exam card's PE bandwidth per pixel implies dcm2niix's readout time."""
    dwi = specs["DTI_1000_96"]
    # FSL's TotalReadoutTime is (ReconMatrixPE - 1) * EffectiveEchoSpacing, and the
    # full readout lasts 1 / (bandwidth per pixel along PE).
    implied = (
        (1.0 / dwi.bw_per_pixel_pe) * (dwi.recon_matrix_pe - 1) / dwi.recon_matrix_pe
    )
    assert implied == pytest.approx(0.0891811, rel=2e-3)
