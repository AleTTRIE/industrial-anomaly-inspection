# Roadmap

## Week 1: baseline
- [x] Install training deps in a venv: `pip install -e ".[train,dev]"` (check the torch CPU/GPU wheel)
- [x] Download MVTec AD to `DATA_ROOT` (default: ../datasets/MVTecAD, next to the repo), ~5 GB
- [x] Check `train.py` imports against the installed anomalib version
- [x] PatchCore + PaDiM on bottle, screw, carpet, metal_nut: image and pixel AUROC
- [x] Results table in the README

## Week 2: industrial angle
- [x] Hold-out split for threshold selection (no leak from the test set)
- [x] Recall vs false-reject-rate curve, cost-based threshold, sensitivity to cost_fn/cost_fp
- [x] Latency benchmark: PyTorch vs ONNX Runtime vs OpenVINO (median, p95, CPU model)
- [x] Heatmap figures: good detections and failure cases
- [x] Put the GitHub link back on the CV once the README is clean

## Week 3: serving
- [ ] Export the best model to ONNX, check output names, fix `inference.py` TODOs
- [ ] Heatmap returned by the API
- [ ] Docker image tested locally (`docker compose up`)
- [ ] Deploy to Cloud Run, live demo link in the README

## C++ inference (asked for by defence/embedded offers, e.g. Thales Elancourt)
- [ ] Run the exported ONNX model through the ONNX Runtime **C++** API: CMake build, same anomaly score as the Python path (tolerance documented)
- [ ] Add its CPU latency to `reports/latency.md`, next to PyTorch / ONNX Runtime Python / OpenVINO
- [ ] Short README section on why C++ for inference (no GIL, explicit memory, no Python runtime to ship)

## Later (only if offers ask for it)
- [ ] CD on tags from GitHub Actions
- [ ] MLflow experiment tracking
- [ ] DVC for data versioning
- [ ] Drift monitoring (Evidently) on degraded images
