"""CPU latency benchmark: PyTorch vs ONNX Runtime vs OpenVINO.

À ÉCRIRE (semaine 2). Consignes :

Objectif : mesurer le temps d'inférence par image (taille de lot 1, sur CPU) pour
chaque moteur, et écrire un tableau dans reports/latency.md.

Une mesure de latence sérieuse :
- fait quelques exécutions "à vide" avant de mesurer (échauffement) ;
- répète la mesure (au moins 100 fois) ;
- rapporte la médiane ET le 95e percentile, pas seulement la moyenne ;
- indique la machine (modèle de CPU) et ce qui est inclus dans le temps mesuré
  (le prétraitement de l'image est-il compté ?).

Indice : time.perf_counter() pour chronométrer.

Questions à pouvoir expliquer ensuite :
- Pourquoi le 95e percentile compte-t-il plus que la moyenne pour une ligne de
  production ?
- Pourquoi la première inférence est-elle beaucoup plus lente que les suivantes ?
"""

import time
from collections.abc import Callable

import numpy as np


def summarize_latency(times_ms: list[float]) -> dict[str, float]:
    """Retourne {"median_ms": ..., "p95_ms": ..., "n": ...} et "ValueError" si la liste est vide"""
    if len(times_ms) == 0:
        raise ValueError("times_ms is empty: no measurement to summarize")
    p95_ms = float(np.percentile(times_ms, 95))
    median_ms = float(np.median(times_ms))
    return {"median_ms": median_ms, "p95_ms": p95_ms, "n": len(times_ms)}


def time_runs(fn: Callable[[], object], n_warmup: int, n_runs: int) -> list[float]:
    """Appelle fn n_warmup fois sans mesurer, puis n_runs fois en chronométrant chaque appel.

    Renvoie la liste des n_runs durées, en millisecondes.
    """
    times_ms = []
    for _ in range(n_warmup):
        fn()
    for _ in range(n_runs):
        start = time.perf_counter()
        fn()
        end = time.perf_counter()
        fn_ms = (end - start) * 1000
        times_ms.append(fn_ms)
    return times_ms
