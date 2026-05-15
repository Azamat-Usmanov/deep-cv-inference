IMAGE ?= deep-cv-inference:latest
TRITON_RELEASE ?= 23.12
SDK_IMAGE ?= nvcr.io/nvidia/tritonserver:$(TRITON_RELEASE)-py3-sdk
SERVER_NAME ?= deep-cv-triton
SERVER_PORTS ?= -p 8000:8000 -p 8001:8001 -p 8002:8002

.PHONY: build server stop client-http client-grpc metrics perf model-analyzer

build:
	docker build --platform linux/amd64 -t $(IMAGE) .

server: build
	docker rm -f $(SERVER_NAME) >/dev/null 2>&1 || true
	docker run --rm --platform linux/amd64 --name $(SERVER_NAME) $(SERVER_PORTS) $(IMAGE)

stop:
	docker rm -f $(SERVER_NAME)

client-http:
	python3 scripts/infer_http.py

client-grpc:
	python3 scripts/infer_grpc.py

metrics:
	python3 scripts/check_metrics.py

perf:
	docker run --rm --platform linux/amd64 -e SERVER_URL=host.docker.internal:8000 -v "$(PWD):$(PWD)" -w "$(PWD)" $(SDK_IMAGE) bash scripts/run_perf_analyzer.sh

model-analyzer: build
	docker rm -f $(SERVER_NAME) >/dev/null 2>&1 || true
	docker run --rm --platform linux/amd64 --net host -v /var/run/docker.sock:/var/run/docker.sock -v "$(PWD):$(PWD)" -w "$(PWD)" $(SDK_IMAGE) bash scripts/run_model_analyzer.sh
