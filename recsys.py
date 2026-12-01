"""Shared building blocks for the Million Song experiments.

Both entry points (baseline.py, calibrate.py) are thin wrappers around this module,
so the split, the models and the metrics cannot drift apart between experiments:

    load -> make_split -> <model> -> recommend -> evaluate

Evaluation protocol (McFee et al. 2012, "The Million Song Dataset Challenge"):
sample test users, hide a random half of each one's songs, rank the songs the user
has not been seen listening to, and score the top-k of that ranking against the hidden half.
Interactions are binary (listened / not), as in the paper.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp

HISTORY_FILE = "User Listening History.csv"   # track_id, user_id, playcount
MUSIC_FILE = "Music Info.csv"                 # track_id, artist, tags, ...
UNKNOWN_TAG = "unknown"

# A model: given the visible interactions of a batch of users (users x songs, binary),
# return a dense score for every song (users x songs). Higher = recommend first.
ScoreFn = Callable[[sp.csr_matrix], np.ndarray]


@dataclass(frozen=True)
class EvalConfig:
    k: int = 500            # ranking cutoff (tau in the paper; 500 is what the contest used)
    n_test: int = 10_000    # test users
    min_songs: int = 10     # test users need this many songs, so each half says something
    seed: int = 0
    batch: int = 500        # users scored at once; bounds memory at batch x n_songs floats

    def __post_init__(self) -> None:
        if self.min_songs < 2:
            raise ValueError("min_songs must be >= 2, otherwise a test user can have no hidden song")


@dataclass(frozen=True)
class Split:
    """One train/test split. Rows of `seen`, `hidden`, `n_hidden` are aligned with `test_ids`."""
    X: sp.csr_matrix          # all users x songs, training interactions (includes test users' visible half)
    songs: pd.Index           # column -> track_id
    users: pd.Index           # row of X -> user_id
    test_ids: np.ndarray      # user_id of each test user
    test_rows: np.ndarray     # row of X for each test user
    seen: sp.csr_matrix       # X[test_rows]
    hidden: sp.csr_matrix     # test users x songs, True where the song was hidden
    n_hidden: np.ndarray      # hidden songs per test user, including songs absent from training
    visible: pd.DataFrame     # training rows of the test users (kept for playcount-based profiles)

    @property
    def n_test(self) -> int:
        return len(self.test_ids)

    @property
    def n_songs(self) -> int:
        return len(self.songs)


# --------------------------------------------------------------------------- data

def load(folder: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the two Kaggle CSVs. Returns (history, music)."""
    folder = Path(folder)
    history = pd.read_csv(folder / HISTORY_FILE, encoding="utf-8-sig")   # files start with a BOM
    music = pd.read_csv(folder / MUSIC_FILE, encoding="utf-8-sig")
    for name, frame, need in ((HISTORY_FILE, history, {"track_id", "user_id", "playcount"}),
                              (MUSIC_FILE, music, {"track_id", "artist", "tags"})):
        if missing := need - set(frame.columns):
            raise ValueError(f"{name} is missing columns: {sorted(missing)}")
    return history, music


def make_split(history: pd.DataFrame, cfg: EvalConfig) -> Split:
    """Sample test users and hide a random half of each one's songs. Deterministic given cfg.seed."""
    rng = np.random.default_rng(cfg.seed)
    per_user = history.groupby("user_id").size()
    eligible = per_user[per_user >= cfg.min_songs].index.to_numpy()
    if len(eligible) == 0:
        raise ValueError(f"no user has >= {cfg.min_songs} songs")
    test_users = rng.choice(eligible, min(cfg.n_test, len(eligible)), replace=False)

    shuffled = history[history.user_id.isin(test_users)].sample(frac=1, random_state=cfg.seed)
    by_user = shuffled.groupby("user_id")
    hidden = shuffled[by_user.cumcount() < by_user.user_id.transform("size") // 2]
    train = history.drop(hidden.index)

    songs = pd.Index(np.sort(train.track_id.unique()))
    users = pd.Index(np.sort(train.user_id.unique()))
    X = sp.csr_matrix((np.ones(len(train), np.float32),
                       (users.get_indexer(train.user_id), songs.get_indexer(train.track_id))),
                      shape=(len(users), len(songs)))

    test_ids = np.sort(test_users)
    test_rows = users.get_indexer(test_ids)      # always found: every test user keeps >= half in train
    row = pd.Index(test_ids).get_indexer(hidden.user_id)
    col = songs.get_indexer(hidden.track_id)     # -1: song only ever appears hidden, no model can rank it
    known = col >= 0
    H = sp.csr_matrix((np.ones(known.sum(), bool), (row[known], col[known])),
                      shape=(len(test_ids), len(songs)))
    return Split(X=X, songs=songs, users=users, test_ids=test_ids, test_rows=test_rows,
                 seen=X[test_rows], hidden=H, n_hidden=np.bincount(row, minlength=len(test_ids)),
                 visible=train[train.user_id.isin(test_users)])


def song_counts(X: sp.csr_matrix) -> np.ndarray:
    """Number of users per song."""
    return np.asarray(X.sum(0)).ravel()


def explorer_score(history: pd.DataFrame, music: pd.DataFrame) -> pd.Series:
    """Per user: entropy (bits) of the playcount-weighted distribution over each song's first tag.

    0 = everything in one tag; higher = listening spread over more tags.
    Only meaningful for users with enough songs; the caller filters.
    """
    # First tag only as the song's "genre": coarse but stable. Full tag vectors are in calibrate.tag_matrix.
    first_tag = music.set_index("track_id").tags.fillna(UNKNOWN_TAG).str.split(",").str[0].str.strip()
    plays = (history.assign(tag=history.track_id.map(first_tag).fillna(UNKNOWN_TAG))
             .groupby(["user_id", "tag"]).playcount.sum())
    p = plays / plays.groupby(level=0).transform("sum")
    return (p * np.log2(1 / p)).groupby(level=0).sum()      # written this way so a pure listener gets 0.0, not -0.0


# --------------------------------------------------------------------------- models

def popularity(split: Split) -> ScoreFn:
    """Same ranking for everyone: most-listened songs first (paper, section 5.1)."""
    pop = song_counts(split.X).astype(np.float64)
    return lambda seen: np.tile(pop, (seen.shape[0], 1))


def same_artist(split: Split, music: pd.DataFrame) -> ScoreFn:
    """Popular songs by artists the user already listens to first, then the rest by popularity (5.2)."""
    pop = song_counts(split.X)
    artist = music.set_index("track_id").artist.reindex(split.songs)
    code = pd.factorize(artist)[0]
    unknown = code < 0                           # a song with no artist must not match other such songs
    code[unknown] = code.max() + 1 + np.arange(unknown.sum())
    song_artist = sp.csr_matrix((np.ones(len(code), np.float32), (np.arange(len(code)), code)))
    boost = pop.max() * 2.0                      # larger than any popularity, so the artist block always leads

    def score(seen: sp.csr_matrix) -> np.ndarray:
        user_artist = (seen @ song_artist) > 0
        by_my_artists = (user_artist.astype(np.float32) @ song_artist.T).toarray()
        return pop + by_my_artists * boost
    return score


def item_cf(split: Split) -> ScoreFn:
    """Item-based CF: score(u, j) = sum over i in u's songs of cos(i, j) / sqrt(n_i), n_i = listeners of i.

    Computed as (seen_n . Xn^T) . Xn, so the songs x songs similarity matrix is never built.
    seen_n scales each of the user's songs by 1 / sqrt(n_i) on top of the cosine, so a popular song
    in the history counts for less. Not plain cosine: dropping that scaling (seen instead of seen_n)
    scores mAP@500 0.2304 against 0.2129 on the seed-0 split. Kept as is because every reported
    item-CF and calibration number was produced with it.
    The MSDC winner (Aiolli 2013) uses asymmetric cosine and a locality exponent instead.
    """
    inv_norm = 1 / np.sqrt(np.maximum(song_counts(split.X), 1))
    Xn = split.X.multiply(inv_norm).tocsr()
    return lambda seen: ((seen.multiply(inv_norm) @ Xn.T) @ Xn).toarray()


def bpr_recommend(split: Split, cfg: EvalConfig, reg: float,
                  factors: int = 32, iterations: int = 100) -> np.ndarray:
    """BPR-MF (paper, 5.3: k=32). Returns top-k song indices; `implicit` does its own ranking."""
    from implicit.bpr import BayesianPersonalizedRanking   # optional dependency, only for this model
    model = BayesianPersonalizedRanking(factors=factors, regularization=reg,
                                        iterations=iterations, random_state=cfg.seed)
    model.fit(split.X, show_progress=False)
    ids, _ = model.recommend(split.test_rows, split.seen, N=cfg.k, filter_already_liked_items=True)
    return ids


# --------------------------------------------------------------------------- ranking + metrics

def top_k(scores: np.ndarray, seen: sp.csr_matrix, k: int) -> np.ndarray:
    """Indices of the k best-scoring songs per row, best first, never one the user already has.

    Overwrites `scores` (the caller's batch) to avoid a second users x songs copy.
    """
    if k >= scores.shape[1]:
        raise ValueError(f"k={k} must be smaller than the catalogue ({scores.shape[1]} songs)")
    scores[seen.nonzero()] = -np.inf
    best = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, best, axis=1), axis=1)
    return np.take_along_axis(best, order, axis=1)


def recommend(score: ScoreFn, split: Split, cfg: EvalConfig) -> np.ndarray:
    """Top-k song indices for every test user, shape (n_test, k)."""
    recs = np.empty((split.n_test, cfg.k), np.int64)
    for start in range(0, split.n_test, cfg.batch):
        seen = split.seen[start:start + cfg.batch]
        recs[start:start + cfg.batch] = top_k(score(seen), seen, cfg.k)
    return recs


def hits(recs: np.ndarray, split: Split, batch: int = 500) -> np.ndarray:
    """Boolean (n_test, k): is the song at each rank one of the user's hidden songs?"""
    out = np.empty(recs.shape, bool)
    for start in range(0, len(recs), batch):
        truth = split.hidden[start:start + batch].toarray()
        out[start:start + batch] = np.take_along_axis(truth, recs[start:start + batch], axis=1)
    return out


def ranking_metrics(hit: np.ndarray, n_hidden: np.ndarray) -> pd.DataFrame:
    """Per-user AP, RR, nDCG, P@10 and recall from a hit matrix, all cut at k = number of columns.

    The five measures of the paper's Table 2 (section 4.2).
    AP is the paper's truncated average precision: precision at each hit,
    summed and divided by min(k, number of hidden songs).
    RR is 1 / rank of the first hit, 0 when the top-k has none.
    nDCG is the usual one: a hit at rank r is worth 1 / log2(r + 1), and the total is divided
    by what a list with every hidden song on top would get.
    """
    k = hit.shape[1]
    rank = np.arange(1, k + 1)
    n_ideal = np.minimum(n_hidden, k)
    discount = 1 / np.log2(rank + 1)
    return pd.DataFrame({
        f"mAP@{k}": ((hit.cumsum(1) / rank) * hit).sum(1) / n_ideal,
        f"MRR@{k}": hit.any(1) / (hit.argmax(1) + 1),
        f"nDCG@{k}": (hit * discount).sum(1) / discount.cumsum()[n_ideal - 1],
        "P@10": hit[:, :10].mean(1),
        f"R@{k}": hit.sum(1) / n_hidden,
    })


def evaluate(recs: np.ndarray, split: Split) -> dict[str, float]:
    """Metrics averaged over test users."""
    return ranking_metrics(hits(recs, split), split.n_hidden).mean().to_dict()


# --------------------------------------------------------------------------- CLI plumbing

def add_eval_args(parser: argparse.ArgumentParser) -> None:
    d = EvalConfig()
    parser.add_argument("data", type=Path, help=f"folder holding '{HISTORY_FILE}' and '{MUSIC_FILE}'")
    parser.add_argument("--n-test", type=int, default=d.n_test, help="number of test users")
    parser.add_argument("--min-songs", type=int, default=d.min_songs, help="minimum songs for a test user")
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--out", type=Path, default=Path("results"), help="folder for the result CSV")


def save(table: pd.DataFrame, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    table.to_csv(path, index=False)
    return path
