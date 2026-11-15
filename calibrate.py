"""Calibrated re-ranking (Steck, RecSys 2018) on top of item-CF, on the same split as baseline.py.

For every test user, take the top candidates of item-CF and greedily build the list I that maximises

    (1 - lam) * s(I)  -  lam * C_KL(p, q(I))

    p    = tag distribution of what the user listened to
    q(I) = tag distribution of the recommended list
    s(I) = sum of the base model's scores

lam = 0 is plain item-CF; raising it trades accuracy for a list that mirrors the user's tag mix.
Results are also broken down by explorer-score tertile.

    python calibrate.py data
    python calibrate.py data --lambdas 0 0.25 0.5 0.75 --top-n 20

Differences from the paper, by necessity or choice:
  * Last.fm tags stand in for movie genres; the base recommender is item-CF.
  * Scores are rescaled to [0, 1] per user so one lambda grid means the same for everyone.
  * Every list position weighs the same in q(I) (the paper also allows rank weights),
    and every listened song weighs the same in p (binary, like the baselines).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.special import rel_entr

import recsys
from recsys import EvalConfig, Split

ALPHA = 0.01                      # the paper's smoothing; keeps KL finite when the list lacks a tag
GROUPS = ("low", "mid", "high")   # explorer-score tertiles


def kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """C_KL(p, q) in bits over the last axis, with q smoothed towards p as in the paper. Broadcasts."""
    return rel_entr(p, (1 - ALPHA) * q + ALPHA * p).sum(-1) / np.log(2)


def rerank(scores: np.ndarray, tags: np.ndarray, profile: np.ndarray, lam: float, n: int) -> np.ndarray:
    """The paper's greedy algorithm, for a batch of users at once.

    scores  (users, candidates)        base-model score of each candidate
    tags    (users, candidates, tags)  p(tag | song) of each candidate
    profile (users, tags)              p(tag | user)
    Returns (users, n): positions into the candidate axis, in the order they were picked.
    """
    n_users = len(scores)
    rows = np.arange(n_users)
    chosen = np.empty((n_users, n), np.int64)
    taken = np.zeros(scores.shape, bool)
    tag_sum = np.zeros_like(profile)
    score_sum = np.zeros(n_users)
    for step in range(n):
        list_tags = (tag_sum[:, None, :] + tags) / (step + 1)     # q(I) if each candidate were added next
        objective = (1 - lam) * (score_sum[:, None] + scores) - lam * kl(profile[:, None, :], list_tags)
        objective[taken] = -np.inf
        pick = objective.argmax(1)
        chosen[:, step] = pick
        taken[rows, pick] = True
        tag_sum += tags[rows, pick]
        score_sum += scores[rows, pick]
    return chosen


def tag_matrix(music: pd.DataFrame, songs: pd.Index) -> np.ndarray:
    """(songs, tags): p(tag | song), each song's weight split equally over its tags.

    Songs without tags get a single shared 'unknown' tag rather than no mass at all,
    so every row sums to 1 and list distributions stay comparable.
    """
    raw = music.set_index("track_id").tags.reindex(songs).fillna(recsys.UNKNOWN_TAG)
    per_song = [sorted({t.strip() for t in s.split(",")}) for s in raw]
    vocab = {tag: i for i, tag in enumerate(sorted({t for tags in per_song for t in tags}))}
    T = np.zeros((len(songs), len(vocab)))
    for row, tags in enumerate(per_song):
        T[row, [vocab[t] for t in tags]] = 1 / len(tags)
    return T


def explorer_groups(split: Split, music: pd.DataFrame) -> np.ndarray:
    """Tertile label per test user, from the explorer score of their visible history."""
    score = recsys.explorer_score(split.visible, music).reindex(split.test_ids)
    # rank first: many users share a score of exactly 0, which would make quantile edges collide
    return pd.qcut(score.rank(method="first"), len(GROUPS), labels=list(GROUPS)).to_numpy()


def run(split: Split, music: pd.DataFrame, cfg: EvalConfig,
        lambdas: tuple[float, ...], top_n: int, n_candidates: int) -> pd.DataFrame:
    """One row per (lambda, user group) with P@n, R@n and C_KL."""
    T = tag_matrix(music, split.songs)
    profile = (split.seen @ T) / np.asarray(split.seen.sum(1))
    score = recsys.item_cf(split)

    per_user = {lam: np.empty((split.n_test, 3)) for lam in lambdas}     # P@n, R@n, C_KL
    for start in range(0, split.n_test, cfg.batch):
        users = slice(start, start + cfg.batch)
        seen = split.seen[users]
        raw = score(seen)
        cand = recsys.top_k(raw.copy(), seen, n_candidates)              # top_k overwrites its input
        cand_scores = np.take_along_axis(raw, cand, axis=1)
        cand_scores = cand_scores / np.maximum(cand_scores[:, :1], 1e-12)
        truth = split.hidden[users].toarray()
        for lam in lambdas:
            picked = rerank(cand_scores, T[cand], profile[users], lam, top_n)
            recs = np.take_along_axis(cand, picked, axis=1)
            n_hit = np.take_along_axis(truth, recs, axis=1).sum(1)
            per_user[lam][users] = np.column_stack([
                n_hit / top_n, n_hit / split.n_hidden[users], kl(profile[users], T[recs].mean(1))])

    group = explorer_groups(split, music)
    rows = []
    for lam in lambdas:
        for name, mask in [("all", slice(None))] + [(g, group == g) for g in GROUPS]:
            p, r, c = per_user[lam][mask].mean(0)
            rows.append({"lambda": lam, "explorer": name, "users": len(per_user[lam][mask]),
                         f"P@{top_n}": p, f"R@{top_n}": r, "C_KL": c})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    recsys.add_eval_args(parser)
    parser.add_argument("--lambdas", nargs="+", type=float, default=[0, 0.5, 0.9, 0.99])
    parser.add_argument("--top-n", type=int, default=10, help="length of the final list")
    parser.add_argument("--candidates", type=int, default=100, help="item-CF candidates to re-rank from")
    args = parser.parse_args(argv)
    if args.top_n > args.candidates:
        parser.error("--top-n cannot exceed --candidates")
    cfg = EvalConfig(n_test=args.n_test, min_songs=args.min_songs, seed=args.seed)

    history, music = recsys.load(args.data)
    split = recsys.make_split(history, cfg)
    print(f"{split.n_test:,} test users | top-{args.top_n} re-ranked from top-{args.candidates} item-CF candidates")

    table = run(split, music, cfg, tuple(args.lambdas), args.top_n, args.candidates)
    print("\nC_KL: lower = the list matches the user's tag mix better\n")
    print(table.to_string(index=False, float_format="%.4f"))
    print(f"\nsaved {recsys.save(table, args.out, 'calibration.csv')}")


if __name__ == "__main__":
    main()
