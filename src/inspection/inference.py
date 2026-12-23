"""ONNX Runtime inference, used by the API. No PyTorch dependency."""

from pathlib import Path

import numpy as np
from PIL import Image


def preprocess(image: Image.Image, size=None) -> np.ndarray:
    # 1. Load as RGB, then float32 in [0, 1]: shape (H, W, 3)
    image = image.convert("RGB")
    array = np.asarray(image).astype(np.float32) / 255.0

    # 2. Optional resize, one channel at a time in PIL float mode ("F"): no rounding to uint8
    if size is not None:
        channels = []
        for c in range(3):
            channel = array[:, :, c]  # (H, W) float32
            channel_image = Image.fromarray(channel)  # mode "F", because float32 2D
            channel_image = channel_image.resize(size, Image.Resampling.BILINEAR)
            channels.append(np.asarray(channel_image))  # back to numpy, (256, 256)
        array = np.stack(channels, axis=2)

    # 3. To (1, 3, H, W)
    array = np.transpose(array, (2, 0, 1))
    array = np.expand_dims(array, axis=0)
    return array


class AnomalyModel:
    """
    Loads the exported ONNX model once and predicts on PIL images.
    Using ONNX Runtime, so no PyTorch dependency is needed for inference
    (the Docker image does not ship PyTorch).
    Also ONNX Runtime is faster than PyTorch for inference on CPU by 1.47x
    (median, 8 threads, reports/latency.md).
    """

    def __init__(self, model_path: str | Path, n_threads: int | None = None):
        import onnxruntime as ort

        options = ort.SessionOptions()
        if n_threads is not None:
            options.intra_op_num_threads = n_threads

        self.session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        _, _, height, width = self.session.get_inputs()[0].shape
        self.input_size = (width, height)  # PIL's resize expects (W, H), ONNX gives (H, W)
        self.output_names = ["pred_score", "anomaly_map"]

    def predict(self, image: Image.Image) -> tuple[float, np.ndarray]:
        """
        Predict anomaly score and map for a single image.
        Input:
            image: PIL.Image, RGB or grayscale, any size.
        Output:
            score: float, raw anomaly score (not a probability).
            anomaly_map: np.ndarray of shape (H, W)
        """
        # Preprocess the image
        input_array = preprocess(image, size=self.input_size)

        # Run inference
        outputs = self.session.run(self.output_names, {self.input_name: input_array})

        # Extract score and anomaly map
        score = float(outputs[0][0])
        anomaly_map = outputs[1][0][0]

        return score, anomaly_map
