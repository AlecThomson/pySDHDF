from __future__ import annotations

from dataclasses import replace

import pytest
import xarray as xr
from conftest import data_path

from sdhdf import SDHDF, join


@pytest.fixture
def two_bands() -> SDHDF:
    return SDHDF.from_file(data_path("uwl_250104_134956.join.hdf"))


def split(obs: SDHDF) -> list[SDHDF]:
    return [obs.select_subbands([sb.label]) for sb in obs.subbands]


def test_join_restores_the_split_bands(two_bands):
    joined = join(split(two_bands))

    assert [sb.label for sb in joined.subbands] == ["band_001", "band_006"]
    for before, after in zip(two_bands.subbands, joined.subbands, strict=True):
        xr.testing.assert_identical(before.astronomy_dataset, after.astronomy_dataset)
        xr.testing.assert_identical(
            before.calibrator_dataset, after.calibrator_dataset
        )
    assert joined.history["PROCESS"].iloc[-1] == "sdhdf.join"
    assert joined.filename is None


def test_band_counts_are_written(two_bands, tmp_path):
    part = split(two_bands)[0]
    assert part.metadata.beam_parameters.table["NUMBER_OF_BANDS"].iloc[0] == 1

    join(split(two_bands)).write(tmp_path / "joined.hdf", progress=False)
    written = SDHDF.from_file(tmp_path / "joined.hdf")
    assert written.metadata.beam_parameters.table["NUMBER_OF_BANDS"].iloc[0] == 2
    assert [sb.label for sb in written.subbands] == ["band_001", "band_006"]


def test_clashing_labels_are_renumbered(two_bands):
    first, second = split(two_bands)
    second = second.map_subbands(lambda sb: replace(sb, label="band_001"))

    joined = join([first, second])

    assert [sb.label for sb in joined.subbands] == ["band_000", "band_001"]


def test_join_refuses_the_same_band_twice(two_bands):
    with pytest.raises(ValueError, match="more than once"):
        join([two_bands, two_bands])


def test_join_refuses_different_scans():
    first = SDHDF.from_file(data_path("uwl_230728_211255.join.hdf"))
    second = SDHDF.from_file(data_path("uwl_230729_075042.join.hdf"))

    with pytest.raises(ValueError, match="in time"):
        join([first, second])


def test_join_needs_two_files(two_bands):
    with pytest.raises(ValueError, match="at least two"):
        join([two_bands])


def test_select_unknown_band(two_bands):
    with pytest.raises(KeyError, match="nope"):
        two_bands.select_subbands(["nope"])


def test_join_leaves_inputs_unchanged(two_bands):
    parts = split(two_bands)
    join(parts)

    assert [[sb.label for sb in part.subbands] for part in parts] == [
        ["band_001"],
        ["band_006"],
    ]
    assert all(
        part.metadata.beam_parameters.table["NUMBER_OF_BANDS"].iloc[0] == 1
        for part in parts
    )
