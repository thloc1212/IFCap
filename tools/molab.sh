#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export LC_ALL=C LANG=C PYTHONUTF8=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export IFCAP_HOME="${IFCAP_HOME:-/marimo/ifcap}"
cmd=${1:-help}
if [[ $cmd == all ]]; then
    shift
    exec python3 -u tools/launch.py "$@"
elif [[ $cmd == tail ]]; then
    shift
    exec python3 -u tools/launch.py --tail-only "$@"
fi
# Molab can omit the script directory from sys.path (Python safe path).
# Use absolute paths so train, evaluation and checkpoint workers can change cwd.
export PYTHONPATH="$PWD/tools:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export RCLONE_CONFIG=/marimo/secrets/rclone.conf
export PATH="$IFCAP_HOME/bin:$PATH"
venv="$PWD/.venv-molab"
if [[ $cmd == setup || $cmd == auto ]]; then
    sha=$(git rev-parse --verify HEAD)
    echo "Preparing IFCap for ${2:-unknown} ($cmd) on $sha"
    python3 tools/molab.py --help >/dev/null
    python3 tools/bootstrap.py
    python3 -c 'import torch, torchvision; assert torch.cuda.is_available(), "Choose a GPU runtime in Molab"; print("Base PyTorch",torch.__version__,torch.cuda.get_device_name(0))'
    if [[ ! -x "$venv/bin/python" ]]; then
        python3 -m venv --system-site-packages "$venv" || uv venv --seed --system-site-packages --python "$(command -v python3)" "$venv"
    fi
    py="$venv/bin/python"
    "$py" -m pip --version >/dev/null || uv pip install --python "$py" pip
    "$py" -c 'import torch, torchvision; print("torch=="+torch.__version__); print("torchvision=="+torchvision.__version__)' > "$venv/gpu.txt"
    "$py" -m pip install --disable-pip-version-check -c "$venv/gpu.txt" -r tools/requirements-molab.txt
    "$py" -m pip install --no-deps --no-build-isolation "clip @ git+https://github.com/openai/CLIP.git@a9b1bf5920416aaeaec965c25dd9e8f98c864f16"
    "$py" -c 'import torch, torchvision, clip, pandas, transformers; from transformers import AdamW; assert torch.cuda.is_available(); print(torch.__version__,transformers.__version__)'
    "$py" src/main.py --help >/dev/null
    "$py" src/validation.py --help >/dev/null
    if [[ " $* " == *" --relations "* ]]; then
        "$py" -m pip install --disable-pip-version-check -c "$venv/gpu.txt" -r tools/requirements-molab.txt \
            "spacy==3.8.21" \
            "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl#sha256=1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85"
        "$py" -c 'import spacy; spacy.load("en_core_web_sm",disable=["ner"])'
        "$py" src/relation_index.py --help >/dev/null
    fi
    if [[ " $* " == *" --disc "* || " $* " == *" --token-disc "* || " $* " == *" --relations "* ]]; then
        "$py" src/evidence_mining.py --help >/dev/null
        "$py" src/token_mining.py --help >/dev/null
        "$py" src/consensus_run.py --help >/dev/null
    elif [[ " $* " == *" --consensus "* || " $* " == *" --released-test "* || " $* " == *" --repair "* || " $* " == *" --extend-repair "* ]]; then
        "$py" src/consensus_run.py --help >/dev/null
    elif [[ " $* " == *" --semantic "* ]]; then
        export PYTHONHASHSEED=30
        "$py" -c 'import fidf, semantic_run'
    elif [[ " $* " == *" --binding "* ]]; then
        "$py" src/binding_run.py --help >/dev/null
    elif [[ " $* " == *" --cpul "* ]]; then
        "$py" src/cpul_train.py --help >/dev/null
    elif [[ " $* " == *" --srr "* ]]; then
        "$py" src/reliance_train.py --help >/dev/null
        "$py" src/reliance_probe.py --help >/dev/null
    elif [[ " $* " == *" --joint "* ]]; then
        "$py" src/joint_train.py --help >/dev/null
    fi
elif [[ "$cmd" == help || "$cmd" == -h || "$cmd" == --help ]]; then
    echo "Background run + tail: bash tools/molab.sh all flickr30k repro-03"
    echo "Input reconstruction: bash tools/molab.sh all flickr30k repair-02 --repair"
    echo "Continue epochs 21-30: bash tools/molab.sh all flickr30k repair-02-ext10 --extend-repair"
    echo "Discriminator: bash tools/molab.sh all flickr30k disc-01 --disc"
    echo "Relation reader: bash tools/molab.sh all flickr30k relations-01 --relations"
    echo "Token discriminator: bash tools/molab.sh all flickr30k token-01 --token-disc"
    echo "Local F_IDF attention: bash tools/molab.sh all flickr30k consensus-01 --consensus"
    echo "F_IDF semantic adapter: bash tools/molab.sh all flickr30k semantic-02 --semantic"
    echo "Semantic binding: bash tools/molab.sh all flickr30k binding-01 --binding"
    echo "Single-stage SRR: bash tools/molab.sh all flickr30k srr-1stage-02 --srr"
    echo "CPUL on frozen repro-02: bash tools/molab.sh all flickr30k cpul-01 --cpul"
    echo "Joint fine-tuning: bash tools/molab.sh all flickr30k cpul-2stage-01 --joint"
    echo "View the session log only: bash tools/molab.sh tail flickr30k repro-03"
    exec python3 tools/molab.py --help
elif [[ ! -x "$venv/bin/python" ]]; then
    echo "Run bash tools/molab.sh setup coco in this checkout first." >&2
    exit 1
fi
export PATH="$venv/bin:$PATH"
JAVA_HOME="$(python -c 'from jdk4py import JAVA_HOME; print(JAVA_HOME)')"
export JAVA_HOME
export PATH="$JAVA_HOME/bin:$PATH"
exec python tools/molab.py "$@"
