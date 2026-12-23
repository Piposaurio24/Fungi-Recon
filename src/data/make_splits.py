"""Split photos into train / val / test by observation, not by image.

Two photos from the same observation are usually the same mushroom, same light, same
background. If one lands in train and the other in test, the test score measures
memory, not recognition. So every observation goes wholly into one split, and the
split is done per species so each one keeps the same 70 / 15 / 15 proportions.

Argentine observations (added to top up rare species) all go to train: validation and
test measure what the app is for, fungi photographed in Chile.

Worldwide observations of safety species (the death cap) go 85% to train and 15% to
"test_world": the few Chilean death caps in test are too few to tell whether the model
catches death caps, so this held-out set is reported separately.

Unverified Chilean observations (country "CLU", only for genus classes such as true morels)
go to train: their labels have not been confirmed, so they must not grade the model.

Observations already in splits.csv keep their split, so adding a species never reshuffles the
others: the test set of the earlier species stays the same and old and new models stay
comparable. A species added later is split with its own random generator. --fresh redoes all.

It also drops images that can't be opened, so training never trips on a bad file.

Usage:
    python src/data/make_splits.py [--fresh]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import IMAGES_DIR, PHOTOS_CSV, SPLITS_CSV  # noqa: E402

SEED = 42
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
WORLD_TEST_FRACTION = 0.15


def readable(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def assign_splits(df: pd.DataFrame, seed: int = SEED, keep: dict | None = None) -> pd.Series:
    """One split label per row; every observation's photos share a label.

    Rows from outside Chile go to train, except a held-out share of worldwide rows ("test_world").
    keep: {observation_id: split} from an earlier run. Species already in it keep their splits;
    new Chilean species get their own generator, seeded by seed and taxon id.
    """
    rng = np.random.default_rng(seed)
    split_of_obs: dict[int, str] = {}
    is_chile = df["country"].eq("CL") if "country" in df else pd.Series(True, index=df.index)
    for o in df.loc[~is_chile, "observation_id"].unique():
        split_of_obs[o] = "train"
    world_rng = np.random.default_rng(seed + 1)  # own generator: the Chilean split doesn't depend on world rows
    is_world = df["country"].eq("WORLD") if "country" in df else pd.Series(False, index=df.index)
    for _, group in df[is_world].groupby("taxon_id"):
        obs = np.sort(group["observation_id"].unique())
        world_rng.shuffle(obs)
        for o in obs[: round(len(obs) * WORLD_TEST_FRACTION)]:
            split_of_obs[o] = "test_world"
    for taxon, group in df[is_chile].groupby("taxon_id"):
        obs = np.sort(group["observation_id"].unique())  # sorted first, so the result depends only on the seed
        if keep is not None and any(o in keep for o in obs):
            # A species split before. Observations missing from the old file had all their photos
            # dropped (unreadable or shared) and will be dropped again; "train" just fills the gap.
            split_of_obs.update({o: keep.get(o, "train") for o in obs})
            continue
        (np.random.default_rng([seed, int(taxon)]) if keep is not None else rng).shuffle(obs)
        n_train = round(len(obs) * FRACTIONS["train"])
        n_val = round(len(obs) * FRACTIONS["val"])
        for i, o in enumerate(obs):
            split_of_obs[o] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return df["observation_id"].map(split_of_obs)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fresh", action="store_true", help="ignore splits.csv and split every species again")
    args = p.parse_args()
    keep = None
    if SPLITS_CSV.exists() and not args.fresh:
        old = pd.read_csv(SPLITS_CSV)
        keep = dict(zip(old["observation_id"], old["split"]))
    df = pd.read_csv(PHOTOS_CSV)
    ok = df["path"].map(lambda p: readable(IMAGES_DIR / p))
    if (~ok).any():
        print(f"Dropping {(~ok).sum()} unreadable images")
    df = df[ok].copy()

    df["split"] = assign_splits(df, keep=keep)

    # A few photos are attached to several observations on iNaturalist, for example one photo
    # of a log used as evidence for two species growing on it. They would carry conflicting labels and
    # could sit in two splits at once, so drop them. Dropping after assigning splits keeps
    # every other photo's split unchanged.
    shared = df["photo_id"].duplicated(keep=False)
    if shared.any():
        print(f"Dropping {shared.sum()} rows: {df.loc[shared, 'photo_id'].nunique()} photos shared by several observations")
    df = df[~shared].copy()
    df["month"] = pd.to_datetime(df["observed_on"], errors="coerce").dt.month

    # Sanity checks: no observation in two splits, no photo twice.
    assert df.groupby("observation_id")["split"].nunique().max() == 1
    assert df["photo_id"].is_unique
    assert df.loc[df["country"].isin(["AR", "CLU"]), "split"].eq("train").all()
    assert df.loc[df["country"] == "WORLD", "split"].isin(["train", "test_world"]).all()

    df.to_csv(SPLITS_CSV, index=False, encoding="utf-8")
    print(f"{len(df)} photos -> {SPLITS_CSV}")
    print(pd.crosstab(df["split"], "photos").join(df.groupby("split")["observation_id"].nunique().rename("observations")))


if __name__ == "__main__":
    main()
