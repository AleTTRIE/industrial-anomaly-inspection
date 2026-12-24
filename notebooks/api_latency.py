import io

from PIL import Image

from inspection.benchmark import DEFAULT_IMAGE, summarize_latency, time_runs
from inspection.config import MODEL_PATH
from inspection.inference import AnomalyModel


def main():
    data = DEFAULT_IMAGE.read_bytes()

    model1 = AnomalyModel(MODEL_PATH)
    model2 = AnomalyModel(MODEL_PATH, n_threads=8)

    def runner1():
        return model1.predict(Image.open(io.BytesIO(data)))

    def runner2():
        return model2.predict(Image.open(io.BytesIO(data)))

    for runner, label in [
        (runner1, "default threads"),
        (runner2, "8 threads"),
        (runner2, "8 threads"),
        (runner1, "default threads"),
    ]:
        score, anomaly_map = runner()
        print(f"{label}: score={score}, anomaly_map.shape={anomaly_map.shape}")
        times = time_runs(runner, n_warmup=5, n_runs=100)
        print(f"{label}:", summarize_latency(times))


if __name__ == "__main__":
    main()
