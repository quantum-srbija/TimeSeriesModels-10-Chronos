#!/usr/bin/env python3
# -*- coding: utf-8 -*-


"""
Hibridne arhitekture za predikciju koje kombinuju deep learning i klasične time-series modele.

10. Chronos: Zero-Shot Foundation Models for Time Series


Amazon-ov Chronos (koji nudi ChronosPipeline)
pip install chronos-forecasting

Pravi forecast za prvih 50 horizonata x 39 serija x 100 sample-ova. CPU + 33M model.
Ako bude predugo (≥ par minuta), smanji NUM_SAMPLES=100 na nešto manje (npr. 20) — ne snižava kvalitet bitno za top-7 rangiranje.

plot za Chronos skorove 1..39, sa top-7 označenim, plus savefig i show
10_chronos_loto_scores.png
bar chart za brojeve 1..39
top-7 iz Chronos predikcije označen crveno
plt.show() da se slika prikaže
putanja plota se upisuje i u TXT
"""


import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import ChronosPipeline
import matplotlib.pyplot as plt
from sklearn.metrics import label_ranking_average_precision_score, roc_auc_score


# =========================
# Loto 7/39 adaptacija (loto7hh_4620_k41.csv) — demo izbačen
# =========================
SEED = 39
np.random.seed(SEED)
torch.manual_seed(SEED)

CSV_PATH = "/Users/4c/Desktop/GHQ/KvantniRegresor/loto7hh_4620_k41.csv"
OUT_TXT = Path("/Users/4c/Desktop/GHQ/TimeSeriesModels/10_Chronos_loto_v2_predikcija.txt")
PLOT_PATH = "/Users/4c/Desktop/GHQ/TimeSeriesModels/10_chronos_loto_scores.png"

N_MIN, N_MAX = 1, 39
K = 7
BACKTEST_N = 100
BACKTEST_CHUNK = 50  # Chronos preporučuje prediction_length <= 64
CONTEXT_LEN = 512
NUM_SAMPLES = 50
MODEL_ID = "amazon/chronos-t5-tiny"

T0 = time.time()
print()
print("START 10_Chronos_loto_v2", datetime.today())
print()

df = pd.read_csv(CSV_PATH).iloc[:, :K].astype(int)
draws = np.sort(df.values, axis=1)
N_total = draws.shape[0]
if not ((draws >= N_MIN) & (draws <= N_MAX)).all():
    raise ValueError("CSV ima brojeve van opsega 1..39.")
for idx, row in enumerate(draws):
    if len(set(row.tolist())) != K:
        raise ValueError(f"Red {idx} nema 7 jedinstvenih brojeva: {row.tolist()}")

print(f"CSV: {CSV_PATH}")
print(f"Broj izvlačenja: {N_total}, brojeva po kolu: {K}")
print(f"Chronos model: {MODEL_ID}, context={CONTEXT_LEN}, samples={NUM_SAMPLES}")
print()


def draws_to_multihot(rows):
    out = np.zeros((rows.shape[0], N_MAX), dtype=np.float32)
    for i, row in enumerate(rows):
        out[i, row - 1] = 1.0
    return out


def chronos_scores(pipeline, series_matrix, prediction_length):
    contexts = [
        torch.tensor(series_matrix[-CONTEXT_LEN:, i], dtype=torch.float32)
        for i in range(series_matrix.shape[1])
    ]
    forecast = pipeline.predict(
        contexts,
        prediction_length=prediction_length,
        num_samples=NUM_SAMPLES,
        temperature=1.0,
        top_k=50,
        top_p=1.0,
    )
    arr = forecast.detach().cpu().numpy()
    if arr.ndim == 2:
        arr = arr[None, :, :]
    median = np.quantile(arr, 0.5, axis=1)  # [39, horizon]
    return median.T  # [horizon, 39]


def chronos_backtest_scores(pipeline, y_full):
    chunks = []
    start = y_full.shape[0] - BACKTEST_N
    for chunk_start in range(start, y_full.shape[0], BACKTEST_CHUNK):
        chunk_len = min(BACKTEST_CHUNK, y_full.shape[0] - chunk_start)
        history = y_full[:chunk_start]
        chunks.append(chronos_scores(pipeline, history, chunk_len))
    return np.vstack(chunks)


def topk_from_scores(scores_1d, k=K):
    s = np.asarray(scores_1d, dtype=float)
    order = np.lexsort((np.arange(N_MAX), -s))
    return np.sort(order[:k] + 1)


def avg_hits(scores_2d, y_true):
    hits = 0
    for i in range(scores_2d.shape[0]):
        true_set = set(np.where(y_true[i] == 1)[0] + 1)
        pred_set = set(topk_from_scores(scores_2d[i]).tolist())
        hits += len(true_set & pred_set)
    return hits / scores_2d.shape[0]


def safe_auc(y_true, scores):
    try:
        return roc_auc_score(y_true, scores, average="macro")
    except Exception:
        return float("nan")


def safe_lrap(y_true, scores):
    try:
        return label_ranking_average_precision_score(y_true.astype(int), scores)
    except Exception:
        return float("nan")


def describe(pick):
    return (
        f"suma={int(pick.sum())}, "
        f"neparnih={int((pick % 2 == 1).sum())}/{K}, "
        f"niskih(<=19)={int((pick <= 19).sum())}/{K}, "
        f"raspon={int(pick.max() - pick.min())}"
    )


Y_full = draws_to_multihot(draws)
Y_back = Y_full[-BACKTEST_N:]

print("Učitavam Chronos zero-shot pipeline ...")
pipeline = ChronosPipeline.from_pretrained(
    MODEL_ID,
    device_map="cpu",
    dtype=torch.float32,
)

print("Chronos back-test (poslednjih 100 izvlačenja) ...")
scores_back = chronos_backtest_scores(pipeline, Y_full)
h_back = avg_hits(scores_back, Y_back)
auc_back = safe_auc(Y_back, scores_back)
lrap_back = safe_lrap(Y_back, scores_back)

print("Chronos predikcija sledećeg kola ...")
next_scores = chronos_scores(pipeline, Y_full, 1)[0]
pick_next = topk_from_scores(next_scores)

assert len(set(pick_next.tolist())) == K, "Chronos nema 7 jedinstvenih brojeva"
assert pick_next.min() >= N_MIN and pick_next.max() <= N_MAX, "Chronos van opsega"
assert list(pick_next) == sorted(pick_next.tolist()), "Chronos nije sortiran"

print()
print("Predikcija sledeće Loto 7/39 kombinacije:")
print(f"Chronos -> {pick_next.tolist()}  ({describe(pick_next)})")
print()

print("Back-test (poslednjih 100 izvlačenja):")
print(f"{'model':<12} {'hits/7':>8} {'hit%':>7} {'AUC':>7} {'LRAP':>7}")
print(f"{'Chronos':<12} {h_back:>8.3f} {100*h_back/K:>6.1f}% {auc_back:>7.3f} {lrap_back:>7.3f}")
print(f"(slučajan baseline ≈ {7*7/39:.3f} hits/7)")
print()

elapsed = time.time() - T0
with OUT_TXT.open("a", encoding="utf-8") as f:
    f.write(f"\n--- {datetime.today()} (seed={SEED}, N={N_total}, model={MODEL_ID}) ---\n")
    f.write(f"Chronos -> {pick_next.tolist()}  ({describe(pick_next)})\n")
    f.write(
        f"back-test: hits/7={h_back:.3f}, AUC={auc_back:.3f}, LRAP={lrap_back:.3f}; "
        f"baseline={7*7/39:.3f}\n"
    )
    f.write(f"plot={PLOT_PATH}\n")
    f.write(f"elapsed={elapsed:.1f}s\n")

print(f"Snimljeno u: {OUT_TXT}")
print()

# Plot: Chronos skorovi za sledeće kolo, top-7 označen crveno.
numbers = np.arange(N_MIN, N_MAX + 1)
colors = ["tab:red" if n in set(pick_next.tolist()) else "tab:blue" for n in numbers]
plt.figure(figsize=(12, 4))
plt.bar(numbers, next_scores, color=colors)
plt.xticks(numbers)
plt.xlabel("Broj")
plt.ylabel("Chronos skor")
plt.title("Chronos Loto 7/39 skorovi za sledeće kolo")
plt.tight_layout()
plt.savefig(PLOT_PATH)
plt.show()
print(f"Plot snimljen u: {PLOT_PATH}")
print()

print("STOP", datetime.today())
print(f"Ukupno vreme: {str(timedelta(seconds=int(elapsed)))}  ({elapsed:.1f} s)")



"""
START 10_Chronos_loto_v2 2026-05-25 21:05:52.218520

CSV: /loto7hh_4620_k41.csv
Broj izvlačenja: 4620, brojeva po kolu: 7
Chronos model: amazon/chronos-t5-tiny, context=512, samples=50

Učitavam Chronos zero-shot pipeline ...
Chronos back-test (poslednjih 100 izvlačenja) ...
Chronos predikcija sledećeg kola ...

Predikcija sledeće Loto 7/39 kombinacije:
Chronos -> [7, 8, 24, 25, 33, 34, 37]  (suma=168, neparnih=4/7, niskih(<=19)=2/7, raspon=30)

Back-test (poslednjih 100 izvlačenja):
model          hits/7    hit%     AUC    LRAP
Chronos         1.130   16.1%   0.464   0.238
(slučajan baseline ≈ 1.256 hits/7)

Snimljeno u: /10_Chronos_loto_v2_predikcija.txt

Plot snimljen u: /10_chronos_loto_scores.png

STOP 2026-05-25 21:11:25.584401
Ukupno vreme: 0:03:04  (184.7 s)
"""
