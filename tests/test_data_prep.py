import numpy as np
import pandas as pd
import pytest

from ai.config import CFG, ROOT
from ai.data_prep import SPLITS, build_matrix, clean_name, split

FRACS = CFG["split"]["fracs"]


@pytest.fixture(scope="module")
def df():
    return build_matrix(ROOT / CFG["paths"]["raw"]).drop_duplicates().reset_index(drop=True)


@pytest.mark.parametrize("raw, clean", [
    ("dischromic _patches", "dischromic_patches"),
    ("spotting_ urination", "spotting_urination"),
    ("foul_smell_of urine", "foul_smell_of_urine"),
    (" skin_rash", "skin_rash"),
])
def test_clean_name(raw, clean):
    assert clean_name(pd.Series([raw]))[0] == clean


def test_matrix_shape(df):
    assert df.shape == (304, 132)
    assert df.Disease.nunique() == 41
    assert set(np.unique(df.iloc[:, 1:])) == {0, 1}


@pytest.mark.parametrize("seed", CFG["split"]["seeds"])
def test_no_patient_in_two_splits(df, seed):
    parts = split(df, FRACS, seed)
    idx = np.concatenate([p.index for p in parts.values()])
    assert len(idx) == len(set(idx)) == len(df)


@pytest.mark.parametrize("seed", CFG["split"]["seeds"])
def test_split_is_stratified(df, seed):
    parts = split(df, FRACS, seed)
    sizes = df.Disease.value_counts()
    for name, frac in zip(SPLITS, FRACS):
        got = parts[name].Disease.value_counts().reindex(sizes.index, fill_value=0)
        assert (abs(got - frac * sizes) <= 1).all(), name
    for name in ("train", "calib", "test"):
        assert parts[name].Disease.nunique() == 41, name


def test_split_seeds_differ(df):
    a, b = (split(df, FRACS, s)["test"].index for s in CFG["split"]["seeds"][:2])
    assert set(a) != set(b)
