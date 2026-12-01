# Million Song Dataset baselines + calibrated re-ranking

Re-runs the baselines of *The Million Song Dataset Challenge* (McFee et al., WWW 2012) on the
Kaggle subset [Million Song Dataset + Spotify + Last.fm](https://www.kaggle.com/datasets/undefinenull/million-song-dataset-spotify-lastfm),
then applies *Calibrated Recommendations* (Steck, RecSys 2018) on top of item-based CF and
breaks the result down by how varied each user's listening is.

## Setup

```bash
pip install -r requirements.txt
```

Download `User Listening History.csv` and `Music Info.csv` from the Kaggle page into `data/`.

## Run

```bash
python baseline.py data                  # paper's baselines + item-CF; BPR over the paper's lambda grid
python baseline.py data --bpr-reg 1e-5   # one BPR setting, much faster
python calibrate.py data                 # calibrated re-ranking, per explorer-score tertile
python charts.py data figs               # figures
python test_recsys.py                    # tests on synthetic data (also runs under pytest)
```

Results are written to `results/`.

## Protocol

As in the MSDC paper: 10,000 test users with at least 10 songs, a random half of each user's
songs hidden, rank the songs the user has not listened to, score the top 500 against the hidden half.
Interactions are binary.

## Results (seed 0)

| model | mAP@500 | MRR@500 | nDCG@500 | P@10 | R@500 | paper mAP* |
|---|---|---|---|---|---|---|
| popularity | 0.0273 | 0.1103 | 0.1244 | 0.0340 | 0.2975 | 0.026 |
| same-artist | 0.1205 | 0.3307 | 0.3184 | 0.1336 | 0.5738 | 0.095 |
| BPR-MF (k=32, reg=1e-5) | 0.1052 | 0.3121 | 0.2794 | 0.1206 | 0.4984 | 0.031 |
| item-CF (cosine, history songs weighted by 1/sqrt(listeners)) | 0.2129 | 0.4961 | 0.4344 | 0.2341 | 0.6787 | – |

\* The paper uses the full set (~380k songs) and a cutoff of 10,000; this subset has ~30k songs.
Compare orderings, not absolute values. The BPR regulariser was picked on the test users, as in the paper.
BPR training is not bit-for-bit repeatable: its row moves by about 0.0003 between runs, the other three do not move.

Calibration (top-10 re-ranked from 100 item-CF candidates, lower C_KL = closer to the user's tag mix):

| lambda | P@10 | C_KL |
|---|---|---|
| 0 | 0.2340 | 2.57 |
| 0.5 | 0.2310 | 1.27 |
| 0.9 | 0.1712 | 0.68 |
| 0.99 | 0.1296 | 0.64 |

Per-group numbers are in `results/calibration.csv`.

## Files

- `recsys.py` – data loading, split, models, metrics (shared)
- `baseline.py`, `calibrate.py` – experiment entry points
- `charts.py` – figures in `figs/`
- `test_recsys.py` – tests

## References

- McFee, Bertin-Mahieux, Ellis, Lanckriet. The Million Song Dataset Challenge. WWW 2012 Companion.
- Steck. Calibrated Recommendations. RecSys 2018.
- Aiolli. Efficient Top-N Recommendation for Very Large Scale Binary Rated Datasets. RecSys 2013.
