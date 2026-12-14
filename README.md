# Chronological Window Selection and Evaluation Reliability in Multimodal Depression Detection

Code and result files for the CSC621 master's project (Qassim University, 2026):
*"Chronological Window Selection and Evaluation Reliability in Multimodal Depression Detection from Social Media"*.

The study re-uses the public **ContextVecNet** implementation
(<https://github.com/shahkhalid/ContextVecNet>) and the public multimodal Twitter
depression dataset (2,803 users, 1,111,920 tweets). No new data were collected,
and no tweets, images or user identifiers are included in this repository.

## Experimental setting

| Item | Value |
|---|---|
| Users | 300 (150 positive / 150 negative), sampled with seed 0 |
| Folds | 5 contiguous folds (users sorted by id, one fifth of each class per fold) |
| Window | K = 16 tweets |
| Training | 2 epochs, frozen CLIP ViT-B/16, Colab T4 GPU |
| Statistics | Paired bootstrap over pooled predictions, 2,000 resamples |

## Experiments

| ID | Question | How it is run |
|---|---|---|
| E1 | Random window vs. fixed window (last 16 tweets) | ContextVecNet with the window-selection switch, 5 folds each |
| E2 | Does the time embedding help? | ContextVecNet with `--position_embeddings zero`, 5 folds |
| E3 | Can plain text separate the classes? | `src/tfidf_baseline.py` (full, no diagnosis words, no diagnosis + period words) |
| E4 | Can posting times alone separate the classes? | Timing-only classifiers (LR, RF) on feature sets A1–A3, run in Google Colab |

## Repository layout

```
src/tfidf_baseline.py   E3: TF-IDF classifier and text ablation
src/bootstrap.py        paired bootstrap for E1 and E2
results/summary.csv     main numbers reported in the paper
results/per_fold_neural.csv  per-fold F1 / AUC of the neural runs
```

## Reproducing

```bash
pip install numpy pandas scikit-learn
python src/tfidf_baseline.py --data /path/to/MultiModalDataset
python src/bootstrap.py --a preds_random.csv --b preds_fixed.csv
```

For E1 and E2, clone ContextVecNet, use the 300-user subset (seed 0) and the
fold assignment above, and run each fold with the random window, the fixed
window, and `--position_embeddings zero`.

The neural runs (E1, E2) and the timing-only classifiers (E4) were run in
Google Colab notebooks, which are available from the author on request.

## Ethics

The dataset concerns mental health. Only aggregate results are published here.
Individual tweets, images and user ids must not be redistributed.
# Chronological Window Selection and Evaluation Reliability in Multimodal Depression Detection

Code and result files for the CSC621 master's project (Qassim University, 2026):
*"Chronological Window Selection and Evaluation Reliability in Multimodal Depression Detection from Social Media"*.

The study re-uses the public **ContextVecNet** implementation
(<https://github.com/shahkhalid/ContextVecNet>) and the public multimodal Twitter
depression dataset (2,803 users, 1,111,920 tweets). No new data were collected,
and no tweets, images or user identifiers are included in this repository.

## Experimental setting

| Item | Value |
|---|---|
| Users | 300 (150 positive / 150 negative), sampled with seed 0 |
| Folds | 5 contiguous folds (users sorted by id, one fifth of each class per fold) |
| Window | K = 16 tweets |
| Training | 2 epochs, frozen CLIP ViT-B/16, Colab T4 GPU |
| Statistics | Paired bootstrap over pooled predictions, 2,000 resamples |

## Experiments

| ID | Question | How it is run |
|---|---|---|
| E1 | Random window vs. fixed window (last 16 tweets) | ContextVecNet with the window-selection switch, 5 folds each |
| E2 | Does the time embedding help? | ContextVecNet with `--position_embeddings zero`, 5 folds |
| E3 | Can plain text separate the classes? | `src/tfidf_baseline.py` (full, no diagnosis words, no diagnosis + period words) |
| E4 | Can posting times alone separate the classes? | Timing-only classifiers (LR, RF) on feature sets A1–A3 — see `notebooks/` |

## Repository layout

```
src/tfidf_baseline.py   E3: TF-IDF classifier and text ablation
src/bootstrap.py        paired bootstrap for E1 and E2
results/summary.csv     main numbers reported in the paper
results/per_fold_neural.csv  per-fold F1 / AUC of the neural runs
notebooks/              Colab notebooks used for the neural runs and E4
```

## Reproducing

```bash
pip install numpy pandas scikit-learn
python src/tfidf_baseline.py --data /path/to/MultiModalDataset
python src/bootstrap.py --a preds_random.csv --b preds_fixed.csv
```

For E1 and E2, clone ContextVecNet, use the 300-user subset (seed 0) and the
fold assignment above, and run each fold with the random window, the fixed
window, and `--position_embeddings zero`.

## Ethics

The dataset concerns mental health. Only aggregate results are published here.
Individual tweets, images and user ids must not be redistributed.
