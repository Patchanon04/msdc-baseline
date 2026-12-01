"""Checks for recsys.py and calibrate.py on tiny hand-made data.

    python test_recsys.py        (or: pytest test_recsys.py)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

import calibrate
import recsys
from recsys import EvalConfig


def clustered(n_users: int = 900, per_cluster: int = 200, songs_each: int = 30, seed: int = 1):
    """Three taste clusters: every user listens only inside their own block of songs."""
    rng = np.random.default_rng(seed)
    rows = [(f"T{s:04d}", f"U{u:04d}", int(rng.integers(1, 20)))
            for u in range(n_users)
            for s in rng.choice(np.arange(per_cluster) + (u % 3) * per_cluster, songs_each, replace=False)]
    history = pd.DataFrame(rows, columns=["track_id", "user_id", "playcount"])
    ids = range(3 * per_cluster)
    music = pd.DataFrame({"track_id": [f"T{s:04d}" for s in ids],
                          "artist": [f"A{s // 10}" for s in ids],
                          "tags": [f"g{s // per_cluster}, shared" for s in ids],
                          "genre": None})
    return history, music


CFG = EvalConfig(k=50, n_test=150, min_songs=10, seed=0, batch=64)


def test_split_hides_half_and_is_reproducible():
    history, _ = clustered()
    a, b = recsys.make_split(history, CFG), recsys.make_split(history, CFG)
    assert (a.test_ids == b.test_ids).all() and (a.hidden != b.hidden).nnz == 0
    assert a.n_test == CFG.n_test
    assert (a.n_hidden == 15).all()                         # 30 songs each -> 15 hidden
    assert (np.asarray(a.seen.sum(1)).ravel() == 15).all()  # ... and 15 left visible
    assert a.seen.multiply(a.hidden).nnz == 0               # a hidden song is never also visible


def test_split_only_tests_users_with_enough_songs():
    history, _ = clustered()
    few = pd.DataFrame({"track_id": ["T0000", "T0001"], "user_id": "tiny", "playcount": 1})
    split = recsys.make_split(pd.concat([history, few], ignore_index=True),
                              EvalConfig(k=50, n_test=10_000, min_songs=10))
    assert "tiny" not in set(split.test_ids) and "tiny" in set(split.users)


def test_top_k_orders_by_score_and_skips_seen():
    scores = np.array([[5.0, 9.0, 1.0, 7.0, 3.0]])
    seen = sp.csr_matrix(np.array([[0, 1, 0, 0, 0]]))       # the best-scoring song is already owned
    assert recsys.top_k(scores, seen, 3).tolist() == [[3, 0, 4]]


def test_ranking_metrics_match_hand_computation():
    # hits at ranks 1 and 3, two hidden songs: AP = (1/1 + 2/3) / 2
    m = recsys.ranking_metrics(np.array([[True, False, True]]), np.array([2]))
    assert abs(m["mAP@3"][0] - (1 + 2 / 3) / 2) < 1e-12
    assert m["R@3"][0] == 1.0
    # one hit of four hidden songs, list shorter than the hidden set: AP divides by k, not by 4
    m = recsys.ranking_metrics(np.array([[False, True]]), np.array([4]))
    assert abs(m["mAP@2"][0] - (1 / 2) / 2) < 1e-12 and m["R@2"][0] == 0.25
    # the two lists worked by hand in the slides: 5 hidden songs, hits at 1, 3, 6 and at 8, 9, 10
    a, b = np.zeros((2, 10), bool)
    a[[0, 2, 5]] = b[[7, 8, 9]] = True
    m = recsys.ranking_metrics(np.array([a, b, np.zeros(10, bool)]), np.array([5, 5, 5]))
    assert m["MRR@10"].tolist() == [1.0, 1 / 8, 0.0]         # first hit at rank 1, at rank 8, no hit
    assert m["nDCG@10"].round(2).tolist() == [0.63, 0.31, 0.0]
    assert m["mAP@10"].round(2).tolist() == [0.43, 0.13, 0.0]


def test_models_rank_in_the_expected_order():
    history, music = clustered()
    split = recsys.make_split(history, CFG)
    score = lambda fn: recsys.evaluate(recsys.recommend(fn, split, CFG), split)[f"mAP@{CFG.k}"]
    pop, artist, cf = (score(recsys.popularity(split)), score(recsys.same_artist(split, music)),
                       score(recsys.item_cf(split)))
    assert pop < artist < cf, (pop, artist, cf)             # more personal signal -> better ranking


def test_same_artist_puts_the_users_artists_first():
    history, music = clustered()
    split = recsys.make_split(history, CFG)
    recs = recsys.recommend(recsys.same_artist(split, music), split, CFG)
    artist = music.set_index("track_id").artist.reindex(split.songs).to_numpy()
    mine = set(artist[split.seen[0].indices])
    n_mine = sum(a in mine for a in artist) - split.seen[0].nnz    # unheard songs by my artists
    lead = min(n_mine, CFG.k)
    assert all(a in mine for a in artist[recs[0, :lead]])


def test_explorer_score_is_entropy_of_first_tags():
    music = pd.DataFrame({"track_id": ["a", "b"], "artist": "x", "tags": ["rock, pop", "jazz"]})
    history = pd.DataFrame({"track_id": ["a", "a", "b"], "user_id": ["one", "two", "two"],
                            "playcount": [5, 3, 3]})
    score = recsys.explorer_score(history, music)
    assert abs(score["one"]) < 1e-12                        # a single tag -> 0 bits
    assert abs(score["two"] - 1.0) < 1e-12                  # two tags, equal plays -> 1 bit


def test_kl_is_zero_for_identical_and_grows_with_mismatch():
    p = np.array([0.7, 0.3, 0.0])
    assert abs(calibrate.kl(p, p)) < 1e-12
    assert calibrate.kl(p, np.array([1.0, 0, 0])) > calibrate.kl(p, np.array([0.6, 0.4, 0]))
    assert np.isfinite(calibrate.kl(p, np.array([0, 0, 1.0])))   # smoothing keeps it finite


def test_rerank_trades_score_for_calibration():
    p = np.array([[0.7, 0.3, 0.0]])
    # six candidates: the four best-scoring are all tag 0, the last two are tag 1
    scores = np.array([[1.0, 0.9, 0.8, 0.7, 0.2, 0.1]])
    tags = np.array([[[1, 0, 0]] * 4 + [[0, 1, 0]] * 2], float)
    plain = calibrate.rerank(scores, tags, p, lam=0, n=3)
    assert plain.tolist() == [[0, 1, 2]]                    # lam = 0 -> the base model's own top-n
    cal = calibrate.rerank(scores, tags, p, lam=0.9, n=3)
    assert (cal >= 4).sum() == 1                            # 70/30 profile -> two of tag 0, one of tag 1
    assert calibrate.kl(p[0], tags[0, cal[0]].mean(0)) < calibrate.kl(p[0], tags[0, plain[0]].mean(0))


def test_tag_matrix_rows_sum_to_one_even_without_tags():
    music = pd.DataFrame({"track_id": ["a", "b", "c"], "tags": ["rock, pop, rock", None, "jazz"]})
    T = calibrate.tag_matrix(music, pd.Index(["a", "b", "c", "not-in-music"]))
    assert np.allclose(T.sum(1), 1) and T.shape == (4, 4)   # jazz, pop, rock, unknown


def test_calibration_end_to_end_lowers_kl():
    history, music = clustered()
    split = recsys.make_split(history, CFG)
    table = calibrate.run(split, music, CFG, lambdas=(0, 0.9), top_n=10, n_candidates=40)
    overall = table[table.explorer == "all"].set_index("lambda")
    assert overall.loc[0.9, "C_KL"] <= overall.loc[0, "C_KL"]
    assert table[table.explorer != "all"].groupby("lambda").users.sum().eq(split.n_test).all()


if __name__ == "__main__":
    tests = {name: fn for name, fn in globals().items() if name.startswith("test_")}
    for name, fn in tests.items():
        fn()
        print("ok  ", name)
    print(f"\n{len(tests)} passed")
