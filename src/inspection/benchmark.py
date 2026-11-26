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

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from inspection.config import DATA_ROOT, IMAGE_SIZE, MODEL_PATH
from inspection.inference import preprocess

DEFAULT_IMAGE = DATA_ROOT / "screw" / "test" / "good" / "000.png"


def summarize_latency(times_ms: list[float]) -> dict[str, float]:
    """Retourne la médiane, ainsi que 3 persentiles (5, 95 et 99)
    et "ValueError" si la liste est vide"""
    if len(times_ms) == 0:
        raise ValueError("times_ms is empty: no measurement to summarize")
    p5_ms = float(np.percentile(times_ms, 5))
    median_ms = float(np.median(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    p99_ms = float(np.percentile(times_ms, 99))
    return {
        "median_ms": median_ms,
        "p5_ms": p5_ms,
        "p95_ms": p95_ms,
        "p99_ms": p99_ms,
        "n": len(times_ms),
    }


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


def make_onnxruntime_runner(
    model_path: Path, input_array: np.ndarray, n_threads: int
) -> Callable[[], object]:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = n_threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model_path, providers=["CPUExecutionProvider"], sess_options=options
    )
    input_name = session.get_inputs()[0].name
    return lambda: session.run(["pred_score", "anomaly_map"], {input_name: input_array})


def make_openvino_runner(
    model_path: Path, input_array: np.ndarray, n_threads: int
) -> Callable[[], object]:
    import openvino as ov
    import openvino.properties as props
    import openvino.properties.hint as hints

    core = ov.Core()
    config = {
        props.inference_num_threads(): n_threads,
        hints.performance_mode(): hints.PerformanceMode.LATENCY,
    }
    compiled = core.compile_model(model_path, "CPU", config)
    request = compiled.create_infer_request()
    score_port = compiled.output("pred_score")
    map_port = compiled.output("anomaly_map")

    def run():
        results = request.infer(input_array)  # un dictionnaire : port vers tableau
        return [results[score_port], results[map_port]]  # même format qu'ORT : [score, carte]

    return run


def parse_args():
    parser = argparse.ArgumentParser(description="CPU Latency with three different engines.")
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=5,
        help="Number of warmup call before taking the run times",
    )
    parser.add_argument("--n-runs", type=int, default=100, help="Number of runs that are mesured")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    return parser.parse_args()


def main():
    args = parse_args()
    input_array = preprocess(Image.open(args.image), size=IMAGE_SIZE)
    input_array = np.ascontiguousarray(input_array)

    runner_ort = make_onnxruntime_runner(
        model_path=MODEL_PATH, input_array=input_array, n_threads=args.threads
    )
    runner_vino = make_openvino_runner(
        model_path=MODEL_PATH, input_array=input_array, n_threads=args.threads
    )

    outputs_ort = runner_ort()
    print(f"runner_ort:{outputs_ort[0]}")
    outputs_vino = runner_vino()
    print(f"runner_vino:{outputs_vino[0]}")

    times_ort = time_runs(runner_ort, n_warmup=args.n_warmup, n_runs=args.n_runs)
    print("ORT:\n", summarize_latency(times_ort), sep="")
    times_vino = time_runs(runner_vino, n_warmup=args.n_warmup, n_runs=args.n_runs)
    print("OpenVINO:\n", summarize_latency(times_vino), sep="")


if __name__ == "__main__":
    main()
