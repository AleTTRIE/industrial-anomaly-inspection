# CPU latency: PyTorch vs ONNX Runtime vs OpenVINO

## Setup
- CPU: Intel Core i7-10700F, 8 cores / 16 threads, Windows 11
- Model: PatchCore, MVTec AD screw, seed 42, input (1, 3, 256, 256), batch size 1
- Image: screw/test/good/000.png
- 5 warmup runs (+ 1 call to print the score), 1000 timed runs per engine, two passes in reversed engine order
- Excluded: model loading, training, warmup. Preprocess timed separately.
- Background programs: browser
- Threads: 8 requested for each engine (= number of physical cores)
- Included: the full graph (backbone, nearest-neighbour search, score and anomaly map)
- Versions: PyTorch 2.14.1+cu126, ONNX Runtime 1.31.0, OpenVINO 2026.4.1, anomalib 2.7.0

## Results (ms, pass 1 / pass 2)
| | p5 | Median | p95 | p99 | Gain vs PyTorch (median) | Score |
|---|---|---|---|---|---|---|
| PyTorch | 602 / 602 | 631 / 626 | 674 / 667 | 701 / 694 | 1.00 | 28.5902 |
| ONNX Runtime | 407 / 406 | 428 / 426 | 466 / 456 | 494 / 469 | 1.47 / 1.47 | 28.590092 |
| OpenVINO | 324 / 324 | 339 / 338 | 434 / 433 | 470 / 483 | 1.86 / 1.85 | 28.590109 |
| Preprocess | 52 / 52 | 54 / 53 | 61 / 58 | 69 / 66 | - | - |

## End to end (preprocess + engine, medians added)
| Engine | Total (ms) | Preprocess share |
|---|---|---|
| PyTorch | 685 / 679 | 8% / 8% |
| ONNX Runtime | 482 / 479 | 11% / 11% |
| OpenVINO | 393 / 392 | 14% / 14% |

## Reading the results
- Median: OpenVINO is 1.26 times faster than ONNX Runtime (428 / 339), and 1.86 times faster than PyTorch (631/339).
- Tail: at p95, OpenVINO is still 5-7 % faster than ORT, but at p99, OpenVINO is only faster in the first pass then slower in the 2nd than ORT.
- Spread(p95 / median): PyTorch 1.07, ORT 1.09, OpenVINO 1.28. OpenVINO is less consistent but its p95 is better than the PyTorch median and nearly the same as ORT median (little slower).
- Choice: I would deploy OpenVINO because it is faster at p5, median and p95; at p99 neither engine wins consistently (one pass each).

## Limitations
- One image, one machine, one model.
- p99 rests on about 10 runs out of 1000.
- Total = sum of medians, not a direct end-to-end measurement.
- PNG is in the OS cache: no disk read measured.
- OpenVINO vs ONNX Runtime gain was 1.12-1.14 in an earlier session, 1.26 here: cause not established.
- 16 threads not compared across engines: in LATENCY mode OpenVINO caps at 8 (hyper-threading off), while PyTorch and ONNX Runtime are configured with 16