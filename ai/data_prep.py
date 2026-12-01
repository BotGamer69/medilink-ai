"""Build the deduplicated 0/1 symptom matrix and the stratified train, val, calib and test splits."""
import numpy as np
import pandas as pd

from ai.config import CFG, ROOT

SPLITS = ("train", "val", "calib", "test")


def clean_name(s: pd.Series) -> pd.Series:
    """Lowercase, trim and collapse runs of spaces and underscores into one underscore."""
    return s.str.strip().str.lower().str.replace(r"[\s_]+", "_", regex=True)


def build_matrix(raw_csv) -> pd.DataFrame:
    """One row per record: Disease, then a 0/1 column per symptom in alphabetical order."""
    raw = pd.read_csv(raw_csv)
    long = raw.melt(id_vars="Disease", ignore_index=False).dropna()
    X = pd.crosstab(long.index, clean_name(long["value"])).clip(upper=1).astype(np.int8)
    X.columns.name = X.index.name = None
    X.insert(0, "Disease", raw["Disease"].str.strip())
    return X


def split(df: pd.DataFrame, fracs, seed: int) -> dict[str, pd.DataFrame]:
    """Stratified split: shuffle within each disease, then cut each disease at the cumulative fractions."""
    shuffled = df.sample(frac=1, random_state=seed)
    g = shuffled.groupby("Disease")
    pos = (g.cumcount() + 0.5) / g["Disease"].transform("size")
    part = np.searchsorted(np.cumsum(fracs)[:-1], pos, side="right")
    return {name: shuffled[part == i].sort_index() for i, name in enumerate(SPLITS)}


def load_splits(seed: int):
    """Deduplicated splits as {name: (X int8, y int)} plus the sorted class list, identical for every seed."""
    df = build_matrix(ROOT / CFG["paths"]["raw"]).drop_duplicates().reset_index(drop=True)
    classes = sorted(df.Disease.unique())
    parts = split(df, CFG["split"]["fracs"], seed)
    return {k: (p.drop(columns="Disease").to_numpy(np.int8), p.Disease.map(classes.index).to_numpy())
            for k, p in parts.items()}, classes


def symptom_names() -> list[str]:
    """Symptom column order of the matrix, shared by every saved model."""
    return list(build_matrix(ROOT / CFG["paths"]["raw"]).columns[1:])


def main():
    full = build_matrix(ROOT / CFG["paths"]["raw"])
    df = full.drop_duplicates().reset_index(drop=True)
    print(f"rows before dedup {len(full)}, after {len(df)}; symptoms {df.shape[1] - 1}, diseases {df.Disease.nunique()}")
    parts = split(df, CFG["split"]["fracs"], CFG["split"]["seed"])
    out = ROOT / CFG["paths"]["processed"]
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'split':<6} {'rows':>5} {'diseases':>9}")
    for name, part in parts.items():
        part.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:<6} {len(part):>5} {part.Disease.nunique():>9}")


if __name__ == "__main__":
    main()
