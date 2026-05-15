import os
import time

import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.delay_seconds = float(os.getenv("IMAGE_STATS_DELAY_MS", "5")) / 1000.0
        self.processing_time_family = pb_utils.MetricFamily(
            name="image_stats_processing_time_seconds_total",
            description="Total model request processing time in seconds.",
            kind=pb_utils.MetricFamily.COUNTER,
        )
        self.inflight_family = pb_utils.MetricFamily(
            name="image_stats_inflight_requests",
            description="Current number of requests processed by the image_stats model.",
            kind=pb_utils.MetricFamily.GAUGE,
        )
        labels = {"model": "image_stats"}
        self.processing_time_metric = self.processing_time_family.Metric(labels=labels)
        self.inflight_metric = self.inflight_family.Metric(labels=labels)

    def execute(self, requests):
        responses = []
        self.inflight_metric.increment(len(requests))
        started_at = time.perf_counter()

        try:
            for request in requests:
                if self.delay_seconds > 0:
                    time.sleep(self.delay_seconds)

                image_tensor = pb_utils.get_input_tensor_by_name(request, "IMAGE")
                images = image_tensor.as_numpy().astype(np.float32, copy=False)

                if images.ndim != 4 or images.shape[-1] != 3:
                    error = pb_utils.TritonError(
                        "IMAGE must have shape [batch, height, width, 3]."
                    )
                    responses.append(pb_utils.InferenceResponse(error=error))
                    continue

                images = np.clip(images, 0.0, 1.0)
                channel_mean = images.mean(axis=(1, 2))
                channel_std = images.std(axis=(1, 2))
                features = np.concatenate([channel_mean, channel_std], axis=1).astype(
                    np.float32
                )

                brightness = channel_mean.mean(axis=1)
                dominant_channel = channel_mean.argmax(axis=1)
                class_id = np.where(brightness < 0.35, 3, dominant_channel).astype(
                    np.int64
                )
                class_id = class_id.reshape((-1, 1))

                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[
                            pb_utils.Tensor("FEATURES", features),
                            pb_utils.Tensor("CLASS_ID", class_id),
                        ]
                    )
                )
        finally:
            elapsed = time.perf_counter() - started_at
            self.processing_time_metric.increment(elapsed)
            self.inflight_metric.increment(-len(requests))

        return responses

    def finalize(self):
        self.processing_time_metric = None
        self.inflight_metric = None
        self.processing_time_family = None
        self.inflight_family = None
