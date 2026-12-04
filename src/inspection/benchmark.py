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

from inspection.config import CATEGORIES, DATA_ROOT, IMAGE_SIZE, MODEL_PATH, MODELS
from inspection.inference import preprocess

DEFAULT_IMAGE = DATA_ROOT / "screw" / "test" / "good" / "000.png"


def summarize_latency(times_ms: list[float]) -> dict[str, float]:
    """Retourne la médiane, ainsi que 3 percentiles (5, 95 et 99)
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


def make_pytorch_runner(
    input_array: np.ndarray, n_threads: int, model_name: str, category: str, seed: int
) -> Callable[[], object]:
    import torch
    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from lightning import seed_everything

    from inspection.evaluate import build_model

    # 1. Entraîner, comme dans export.py (environ 1 min, hors chronomètre)
    seed_everything(seed)
    datamodule = MVTecAD(root=DATA_ROOT, category=category, num_workers=0)
    model = build_model(model_name)
    Engine().fit(model=model, datamodule=datamodule)

    # 2. Préparer pour l'inférence CPU
    torch.set_num_threads(n_threads)
    model = model.to("cpu")
    model.eval()
    input_tensor = torch.from_numpy(input_array)

    def run():
        with torch.inference_mode():
            output = model(input_tensor)
        return [output.pred_score, output.anomaly_map]

    return run


ENGINES = ["ort", "openvino", "pytorch"]


def parse_args():
    parser = argparse.ArgumentParser(description="CPU Latency with three different engines.")
    parser.add_argument(
        "--n-warmup",
        type=int,
        default=5,
        help="Number of warmup call before taking the run times",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        choices=ENGINES,
        default=ENGINES,
    )
    parser.add_argument("--n-runs", type=int, default=100, help="Number of runs that are mesured")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="patchcore",
        help="Name of the model to benchmark. (models/model.onnx est le patchcore/screw/42)",
    )
    parser.add_argument(
        "--category", choices=CATEGORIES, default="screw", help="MVTec AD category to benchmark on."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    return parser.parse_args()


def main():
    args = parse_args()
    input_array = preprocess(Image.open(args.image), size=IMAGE_SIZE)
    input_array = np.ascontiguousarray(input_array)

    def create_runner(name):
        match name:
            case "ort":
                return make_onnxruntime_runner(
                    model_path=MODEL_PATH, input_array=input_array, n_threads=args.threads
                )
            case "openvino":
                return make_openvino_runner(
                    model_path=MODEL_PATH, input_array=input_array, n_threads=args.threads
                )
            case "pytorch":
                return make_pytorch_runner(
                    input_array=input_array,
                    n_threads=args.threads,
                    model_name=args.model,
                    category=args.category,
                    seed=args.seed,
                )
            case _:
                raise ValueError(f"Unknown engine: {name}")

    def benchmark(runner: Callable[[], object], label: str):
        times = time_runs(runner, n_warmup=args.n_warmup, n_runs=args.n_runs)
        print(f"{label}:", summarize_latency(times))

    print(f"Args: {vars(args)}")

    benchmark(
        lambda: preprocess(Image.open(args.image), size=IMAGE_SIZE),
        "preprocess (decode + resize + normalize)",
    )
    for engine in args.engines:
        runner = create_runner(engine)
        outputs = runner()
        print(f"{engine}:{outputs[0]}")
        benchmark(runner, engine)


if __name__ == "__main__":
    main()
