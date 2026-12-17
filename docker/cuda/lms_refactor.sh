#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Upgrade only the dedicated container. For offline use, stage the complete
# compatible wheel set under /workspace/wheels inside the container first.
set -euo pipefail
name=lms_refactor
src=/workspace/vllm-plugin-FL
version=0.35.0
cd "$(dirname "$0")/../.."

if ! docker container inspect "$name" >/dev/null 2>&1; then
    : "${BASE_IMAGE_ID:?Pass a locally loaded vLLM image ID to create lms_refactor}"
    gpu=${GPU_ID:-0}
    [[ "$gpu" =~ ^[0-9]+$ && "$BASE_IMAGE_ID" =~ ^sha256:[a-f0-9]{64}$ ]] || exit 2
    gpu_args=(--gpus "device=$gpu")
    # The H100 pool may require device selection via a runtime mount.
    if [[ ${NVIDIA_DEVICE_MOUNT:-0} == 1 ]]; then
        libs=$(docker image inspect -f '{{range .Config.Env}}{{println .}}{{end}}' \
            "$BASE_IMAGE_ID" | sed -n 's/^LD_LIBRARY_PATH=//p')
        gpu_args=(--runtime=nvidia -e "NVIDIA_VISIBLE_DEVICES=$gpu"
            -v "/dev/null:/var/run/nvidia-container-devices/$gpu:ro"
            -e "LD_LIBRARY_PATH=/usr/local/cuda/compat:$libs")
    fi
    docker run --pull=never -d --name "$name" "${gpu_args[@]}" --shm-size=8g \
        --workdir "$src" --entrypoint /bin/sleep "$BASE_IMAGE_ID" infinity
fi
docker exec "$name" mkdir -p "$src"
# Reusing the container must preserve any in-progress edits.
if [[ -z "$(docker exec "$name" ls -A "$src")" ]]; then
    if [[ -e .git ]]; then
        git archive HEAD | docker cp - "$name:$src/"
    else
        tar -cf - vllm_fl tests docker pyproject.toml setup.py requirements csrc README.md LICENSE |
            docker cp - "$name:$src/"
    fi
fi

docker exec -i -w "$src" "$name" bash -se -- "$version" <<'CONTAINER'
set -euo pipefail
python3 -c 'import sys; assert (3, 11) <= sys.version_info[:2] < (3, 14), sys.version'
args=()
if [[ -d /workspace/wheels ]]; then
    args=(--no-index --find-links=/workspace/wheels)
fi
python3 -m pip install --upgrade --only-binary=:all: "${args[@]}" "vllm==$1"
python3 -m pip check
python3 - "$1" <<'PY'
import sys
import torch
import vllm

assert vllm.__version__.split("+")[0] == sys.argv[1], vllm.__version__
assert "H100" in torch.cuda.get_device_name(0)
x = torch.arange(16, device="cuda")
assert x.sum().item() == 120
print(vllm.__version__, torch.cuda.get_device_name(0))
PY
python3 -m unittest discover -s tests/architecture -v
python3 -c 'from vllm_fl.models.qwen4_exp import model, mtp'
CONTAINER
