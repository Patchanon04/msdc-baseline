"""Baselines of the Million Song Dataset Challenge paper, re-run on the Kaggle subset.

Reproduces Table 2 of McFee et al. (2012): popularity, same-artist, BPR-MF,
plus item-based CF (the family of method that won the contest) as a stronger reference.

    python baseline.py data                         # everything, BPR over the paper's lambda grid
    python baseline.py data --models popularity item-cf
    python baseline.py data --bpr-reg 1e-5          # one BPR setting instead of the grid

Numbers are not comparable to the paper in absolute terms: this subset has ~30k songs
against ~380k, and the paper reports tau = 10^4. Compare orderings, not values.
"""
from __future__ import annotations

import argparse

import pandas as pd

import recsys
from recsys import EvalConfig, Split

MODELS = ("popularity", "same-artist", "bpr", "item-cf")
PAPER_REG_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)                    # section 5.3
PAPER_MAP = {"popularity": 0.026, "same-artist": 0.095, "bpr": 0.031}   # Table 2


def describe(history: pd.DataFrame, music: pd.DataFrame, cfg: EvalConfig) -> None:
    """Print what the data looks like before any modelling."""
    per_user = history.groupby("user_id").size()
    per_song = history.groupby("track_id").size()
    top_1pct = per_song.nlargest(max(1, len(per_song) // 100)).sum() / len(history)
    explorer = recsys.explorer_score(history, music)
    quantiles = lambda s, q: s.quantile(q).round(2).tolist()

    print(f"records {len(history):,} | users {len(per_user):,} | songs {len(per_song):,}"
          f" | density {len(history) / (len(per_user) * len(per_song)):.2e}")
    print(f"songs per user   median {per_user.median():.0f}  mean {per_user.mean():.1f}  max {per_user.max()}")
    print(f"users per song   median {per_song.median():.0f}  mean {per_song.mean():.1f}  max {per_song.max()}")
    print(f"playcount        50/90/99th pct {quantiles(history.playcount, [.5, .9, .99])}")
    print(f"top 1% of songs  {top_1pct:.1%} of all interactions")
    print(f"users with >= {cfg.min_songs} songs: {(per_user >= cfg.min_songs).mean():.1%}")
    print(f"missing genre {music.genre.isna().mean():.0%} | missing tags {music.tags.isna().mean():.0%}")
    print(f"explorer score   10/50/90th pct {quantiles(explorer, [.1, .5, .9])}  max {explorer.max():.2f}\n")


def run(split: Split, music: pd.DataFrame, cfg: EvalConfig,
        models: tuple[str, ...], bpr_reg: tuple[float, ...]) -> pd.DataFrame:
    scorers = {
        "popularity": lambda: recsys.popularity(split),
        "same-artist": lambda: recsys.same_artist(split, music),
        "item-cf": lambda: recsys.item_cf(split),
    }
    rows = []

    def record(name: str, recs, paper_key: str | None = None) -> None:
        rows.append({"model": name, **recsys.evaluate(recs, split),
                     "paper mAP": PAPER_MAP.get(paper_key or name)})
        print(f"  done: {name}", flush=True)

    for name in models:
        if name == "bpr":
            # Like the paper, the regulariser is chosen on the same users the result is reported on.
            # Hold out a validation split before quoting the best row as a tuned result.
            for reg in bpr_reg:
                record(f"bpr (reg={reg:g})", recsys.bpr_recommend(split, cfg, reg), "bpr")
        else:
            record(name, recsys.recommend(scorers[name](), split, cfg))
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    recsys.add_eval_args(parser)
    parser.add_argument("--k", type=int, default=EvalConfig().k, help="ranking cutoff (tau)")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--bpr-reg", nargs="+", type=float, default=list(PAPER_REG_GRID),
                        help="BPR regularisation values to try (default: the paper's grid)")
    args = parser.parse_args(argv)
    cfg = EvalConfig(k=args.k, n_test=args.n_test, min_songs=args.min_songs, seed=args.seed)

    history, music = recsys.load(args.data)
    describe(history, music, cfg)
    split = recsys.make_split(history, cfg)
    print(f"{split.n_test:,} test users, half of each one's songs hidden, top-{cfg.k} ranked")

    table = run(split, music, cfg, tuple(args.models), tuple(args.bpr_reg))
    print("\n" + table.to_string(index=False, float_format="%.4f", na_rep="-"))
    print(f"\nsaved {recsys.save(table, args.out, 'baseline.csv')}")


if __name__ == "__main__":
    main()
