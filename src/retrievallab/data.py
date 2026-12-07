"""MovieLens-1M download, temporal leave-one-out splits and item metadata.

Split protocol (per user, sorted by timestamp):

* last interaction  -> test
* second to last    -> validation
* a random 10% of the rest -> ``ope_relevant`` (used only by the OPE simulator)
* everything else   -> train

The OPE holdout is removed from training so the logging and target policies
never see the relevance labels used to score them.
"""
from __future__ import annotations

import json
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ML_1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
GENRE_INDEX = {g: k for k, g in enumerate(GENRES)}
YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


@dataclass
class Dataset:
    train: sp.csr_matrix
    val: dict[int, int]
    test: dict[int, int]
    ope_relevant: dict[int, set[int]]
    n_users: int
    n_items: int
    user_ids: np.ndarray
    item_ids: np.ndarray
    titles: list[str]
    genres: np.ndarray
    genre_names: list[str]
    years: np.ndarray
    item_mean_rating: np.ndarray
    item_popularity: np.ndarray
    name: str = "ml-1m"
    stats: dict = field(default_factory=dict)

    @property
    def density(self) -> float:
        return self.train.nnz / (self.n_users * self.n_items)

    def user_activity(self) -> np.ndarray:
        return np.diff(self.train.indptr)


def download_ml_1m(dest: str | Path = "data") -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / "ml-1m" / "ratings.dat"
    if target.exists():
        return target
    archive = dest / "ml-1m.zip"
    if not archive.exists():
        print(f"downloading {ML_1M_URL} ...")
        urllib.request.urlretrieve(ML_1M_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(dest)
    return target


def _read_ratings(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep="::", engine="python", names=["user", "item", "rating", "ts"]
    )
    return df


def _read_movies(path: str | Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("::")
            if len(parts) != 3:
                continue
            rows.append((int(parts[0]), parts[1], parts[2]))
    return pd.DataFrame(rows, columns=["item", "title", "genres"])


def prepare_dataset(
    data_dir: str | Path = "data",
    min_rating: int = 4,
    ope_frac: float = 0.1,
    min_interactions: int = 5,
    seed: int = 42,
) -> Dataset:
    """Download, filter, split and return a :class:`Dataset`."""
    data_dir = Path(data_dir)
    ratings_path = download_ml_1m(data_dir)
    movies_path = data_dir / "ml-1m" / "movies.dat"

    df = _read_ratings(ratings_path)
    df = df[df["rating"] >= min_rating].copy()

    counts = df.groupby("user").size()
    keep_users = counts[counts >= min_interactions].index
    df = df[df["user"].isin(keep_users)].copy()

    users = np.sort(df["user"].unique())
    items = np.sort(df["item"].unique())
    user_map = {u: k for k, u in enumerate(users)}
    item_map = {i: k for k, i in enumerate(items)}
    df["u"] = df["user"].map(user_map).astype(np.int32)
    df["i"] = df["item"].map(item_map).astype(np.int32)

    n_users, n_items = len(users), len(items)
    df = df.sort_values(["u", "ts", "i"], kind="mergesort").reset_index(drop=True)

    val: dict[int, int] = {}
    test: dict[int, int] = {}
    ope: dict[int, set[int]] = {}
    train_rows: list[tuple[int, int]] = []
    rng = np.random.default_rng(seed)

    for u, g in df.groupby("u", sort=True):
        seq = g["i"].to_numpy()
        test[int(u)] = int(seq[-1])
        val[int(u)] = int(seq[-2])
        remaining = seq[:-2]
        n_ope = max(1, int(round(ope_frac * len(seq))))
        n_ope = min(n_ope, max(0, len(remaining) - 1))
        if n_ope > 0:
            pick = rng.choice(len(remaining), size=n_ope, replace=False)
            ope[int(u)] = {int(remaining[j]) for j in pick}
            mask = np.ones(len(remaining), dtype=bool)
            mask[pick] = False
            train_rows.extend((int(u), int(i)) for i in remaining[mask])
        else:
            ope[int(u)] = set()
            train_rows.extend((int(u), int(i)) for i in remaining)

    rows = np.asarray(train_rows, dtype=np.int64)
    train = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows[:, 0], rows[:, 1])),
        shape=(n_users, n_items),
    )
    train.sum_duplicates()
    train.data[:] = 1.0

    movies = _read_movies(movies_path).drop_duplicates("item").set_index("item")
    movies = movies.reindex(items)
    titles = movies["title"].fillna("").tolist()

    genres = np.zeros((n_items, len(GENRES)), dtype=np.float32)
    for k, g in enumerate(movies["genres"].fillna("")):
        for name in str(g).split("|"):
            if name in GENRE_INDEX:
                genres[k, GENRE_INDEX[name]] = 1.0

    years = np.array(
        [float(m.group(1)) if (m := YEAR_RE.search(t)) else 0.0 for t in titles],
        dtype=np.float32,
    )

    item_mean = df.groupby("i")["rating"].mean().reindex(range(n_items)).fillna(0.0)
    item_pop = np.asarray(train.sum(axis=0)).ravel()

    stats = {
        "n_users": n_users,
        "n_items": n_items,
        "n_interactions": int(df.shape[0]),
        "n_train": int(train.nnz),
        "n_val": len(val),
        "n_test": len(test),
        "n_ope_users": sum(1 for v in ope.values() if v),
        "n_ope_relevant": int(sum(len(v) for v in ope.values())),
        "density": float(train.nnz / (n_users * n_items)),
        "min_rating": min_rating,
        "seed": seed,
    }

    return Dataset(
        train=train,
        val=val,
        test=test,
        ope_relevant=ope,
        n_users=n_users,
        n_items=n_items,
        user_ids=users,
        item_ids=items,
        titles=titles,
        genres=genres,
        genre_names=GENRES,
        years=years,
        item_mean_rating=item_mean.to_numpy(dtype=np.float32),
        item_popularity=item_pop.astype(np.float32),
        stats=stats,
    )


def save_dataset(ds: Dataset, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    val_users = np.array(sorted(ds.val), dtype=np.int64)
    test_users = np.array(sorted(ds.test), dtype=np.int64)
    ope_pairs = [(u, i) for u, items in sorted(ds.ope_relevant.items()) for i in sorted(items)]
    ope_users = np.array([p[0] for p in ope_pairs], dtype=np.int64)
    ope_items = np.array([p[1] for p in ope_pairs], dtype=np.int64)

    np.savez_compressed(
        path,
        train_data=ds.train.data,
        train_indices=ds.train.indices,
        train_indptr=ds.train.indptr,
        train_shape=np.array(ds.train.shape),
        val_users=val_users,
        val_items=np.array([ds.val[u] for u in val_users], dtype=np.int64),
        test_users=test_users,
        test_items=np.array([ds.test[u] for u in test_users], dtype=np.int64),
        ope_users=ope_users,
        ope_items=ope_items,
        user_ids=ds.user_ids,
        item_ids=ds.item_ids,
        genres=ds.genres,
        years=ds.years,
        item_mean_rating=ds.item_mean_rating,
        item_popularity=ds.item_popularity,
    )
    meta = {
        "name": ds.name,
        "titles": ds.titles,
        "genre_names": ds.genre_names,
        "stats": ds.stats,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def load_dataset(path: str | Path) -> Dataset:
    path = Path(path)
    z = np.load(path, allow_pickle=False)
    shape = tuple(int(x) for x in z["train_shape"])
    train = sp.csr_matrix(
        (z["train_data"], z["train_indices"], z["train_indptr"]), shape=shape
    )
    meta = json.loads(path.with_suffix(".json").read_text())
    ope: dict[int, set[int]] = {}
    for u, i in zip(z["ope_users"].tolist(), z["ope_items"].tolist(), strict=True):
        ope.setdefault(int(u), set()).add(int(i))
    return Dataset(
        train=train,
        val={int(u): int(i) for u, i in zip(z["val_users"], z["val_items"], strict=True)},
        test={int(u): int(i) for u, i in zip(z["test_users"], z["test_items"], strict=True)},
        ope_relevant=ope,
        n_users=shape[0],
        n_items=shape[1],
        user_ids=z["user_ids"],
        item_ids=z["item_ids"],
        titles=meta["titles"],
        genres=z["genres"],
        genre_names=meta["genre_names"],
        years=z["years"],
        item_mean_rating=z["item_mean_rating"],
        item_popularity=z["item_popularity"],
        name=meta.get("name", "ml-1m"),
        stats=meta.get("stats", {}),
    )


def processed_path(data_dir: str | Path = "data") -> Path:
    return Path(data_dir) / "processed" / "dataset.npz"


def get_dataset(data_dir: str | Path = "data", **kwargs) -> Dataset:
    """Load the processed dataset if present, otherwise build and save it."""
    path = processed_path(data_dir)
    if path.exists():
        return load_dataset(path)
    ds = prepare_dataset(data_dir, **kwargs)
    save_dataset(ds, path)
    return ds
