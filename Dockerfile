FROM nvcr.io/nvidia/tritonserver:23.12-py3

WORKDIR /workspace

COPY model_repository /models

ENV IMAGE_STATS_DELAY_MS=5

EXPOSE 8000 8001 8002

CMD ["tritonserver", "--model-repository=/models", "--allow-metrics=true", "--allow-gpu-metrics=false"]
