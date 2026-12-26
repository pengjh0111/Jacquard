#!/usr/bin/env bash
# Build in the Jacquard environment, then install into a new wheel-only overlay.
set -euo pipefail
: "${OUT:?fresh absolute scratch path}" "${CUDA_VISIBLE_DEVICES:?one physical GPU}"
test -z "$(git status --porcelain)"
unset PYTHONPATH JQ_VLLM VLLM_PLUGINS
python -m pip wheel . --no-build-isolation --no-deps -w "$OUT/wheel"
python -m venv --without-pip "$OUT/service"
site=$("$OUT/service/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
echo "${VLLM_SITE:-/workspace/llm-stack/envs/vllm/lib/python3.10/site-packages}" > "$site/base.pth"
python -m pip install --no-deps --target "$site" "$OUT"/wheel/*.whl
export PATH="$OUT/service/bin:$PATH"
python -c 'import jacquard as jq, sys; assert jq.__file__.startswith(sys.prefix)'
bash reports/m5.2/experiments/vllm/run.sh
