#!/usr/bin/env bash
set -euo pipefail

rm -rf artifacts/model_analyzer/checkpoints artifacts/model_analyzer/output reports/model_analyzer
mkdir -p artifacts/model_analyzer reports/model_analyzer

model-analyzer profile \
  --config-file profiling/model_analyzer_config.yaml \
  --override-output-model-repository
