#!/bin/sh
# Prepare a pod for pose extraction. Run once from the repo root. Environments and the InstantHMR source go on
# the volume, so later pods only need the apt step.
#
#   sh scripts/pod_setup.sh
#   /workspace/envs/mediapipe/bin/python  scripts/extract_poses.py rehab24 mediapipe  --data /workspace/datasets --out /workspace/poses --models /workspace/models
#   /workspace/envs/instanthmr/bin/python scripts/extract_poses.py rehab24 instanthmr --data /workspace/datasets --out /workspace/poses --instanthmr-source /workspace/third_party/InstantHMR
set -e
ENVS=${ENVS:-/workspace/envs}
THIRD=${THIRD:-/workspace/third_party}
INSTANTHMR_COMMIT=6b187eada5cf1deac6a2eaa1a85edcad7bfba660
export UV_LINK_MODE=copy PATH="$HOME/.local/bin:$PATH"

apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg git curl ca-certificates libgl1 libglib2.0-0 libegl1 libgles2
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# The environments on the volume link to interpreters on the pod's own disk, which a new pod does not have yet.
apt-get install -y -qq python3.12
uv python install 3.11

if [ ! -x "$ENVS/mediapipe/bin/python" ]; then
    uv venv --python 3.12 "$ENVS/mediapipe"
    uv pip install --python "$ENVS/mediapipe/bin/python" "mediapipe==1.3.0" numpy
fi

if [ ! -x "$ENVS/instanthmr/bin/python" ]; then
    uv venv --python 3.11 "$ENVS/instanthmr"
    uv pip install --python "$ENVS/instanthmr/bin/python" numpy opencv-python-headless huggingface_hub \
        "onnxruntime-gpu[cuda,cudnn]==1.26.*"
fi

if [ ! -d "$THIRD/InstantHMR" ]; then
    git clone https://github.com/Naturalpad-studio/InstantHMR.git "$THIRD/InstantHMR"
    git -C "$THIRD/InstantHMR" checkout "$INSTANTHMR_COMMIT"
fi
echo "pod ready"
