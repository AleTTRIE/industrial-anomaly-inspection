import argparse
import collections
import json

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from torch.profiler import ProfilerActivity, profile

from inspection.benchmark import DEFAULT_IMAGE, make_pytorch_runner
from inspection.config import IMAGE_SIZE, MODEL_PATH, RESULTS_DIR
from inspection.inference import preprocess


def pytorch_profiler(input_array):
    runner = make_pytorch_runner(
        input_array=input_array,
        n_threads=8,
        model_name="patchcore",
        category="screw",
        seed=42,
    )
    print("threads torch :", torch.get_num_threads())
    for _ in range(5):
        runner()

    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        for _ in range(5):
            runner()

    table1 = prof.key_averages(group_by_input_shape=True).table(
        sort_by="self_cpu_time_total", row_limit=20
    )
    table2 = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20)
    output_path = RESULTS_DIR / "profile_torch_8threads.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(table1)
        f.write("\n\n")
        f.write(table2)
    print("profil écrit dans", output_path)


def ort_profiler(input_array):
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.intra_op_num_threads = 8
    options.inter_op_num_threads = 1
    options.profile_file_prefix = str(RESULTS_DIR / "ort_profile")
    session = ort.InferenceSession(MODEL_PATH, options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    for _ in range(10):  # 5 d'échauffement + 5 mesurés, voir la remarque plus bas
        session.run(None, {input_name: input_array})

    profile_path = session.end_profiling()  # renvoie le nom du fichier JSON écrit
    with open(profile_path) as f:
        events = json.load(f)

    nodes = [e for e in events if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]

    n_warmup, n_runs = 5, 10
    per_run = len(nodes) // n_runs
    assert len(nodes) % n_runs == 0
    measured = nodes[n_warmup * per_run :]
    one_run = measured[:per_run]

    # 1. Total par type d'opération, en ms par image
    totals = collections.Counter()
    for e in measured:
        totals[e["args"]["op_name"]] += e["dur"]
    print("ms par image, par type d'opération :")
    for op_name, total_us in totals.most_common(15):
        print(f"  {op_name:15} {(total_us / ((n_runs - n_warmup) * 1000)):8.1f}")

    # 2. La question décisive : Pow et ReduceSum
    print("Pow / ReduceSum :")
    for e in one_run:
        if e["args"]["op_name"] in ["Pow", "ReduceSum"]:
            print("  ", e["args"]["op_name"], e["args"]["input_type_shape"])

    # 3. Les opérations sur la matrice des distances
    print("Opérations sur [1024, 32768] :")
    for e in one_run:
        shapes = [list(d.values())[0] for d in e["args"]["input_type_shape"]]
        if shapes[0] == [1024, 32768]:
            print("  ", e["args"]["op_name"], e["dur"] / 1000, "ms")


def parse_args():
    parser = argparse.ArgumentParser(description="CPU Latency with three different engines.")
    parser.add_argument("--engine", choices=["ort", "pytorch"], required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    input_array = preprocess(Image.open(DEFAULT_IMAGE), size=IMAGE_SIZE)
    input_array = np.ascontiguousarray(input_array)
    if args.engine == "pytorch":
        pytorch_profiler(input_array=input_array)
    elif args.engine == "ort":
        ort_profiler(input_array=input_array)


if __name__ == "__main__":
    main()
