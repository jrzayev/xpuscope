#!/usr/bin/env bash

# Created by Javid Rzayev

set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

NPU_VERSION=1.39.1
NPU_URL="https://github.com/intel/linux-npu-driver/releases/download/v${NPU_VERSION}/linux-npu-driver-v${NPU_VERSION}.20261119-44517102376-ubuntu2404.tar.gz"
IGC_VERSION=2.38.2
GPU_VERSION=26.27.39122.11
IGC_URL="https://github.com/intel/intel-graphics-compiler/releases/download/v${IGC_VERSION}"
GPU_URL="https://github.com/intel/compute-runtime/releases/download/${GPU_VERSION}"
OV_VERSION="2026.4.*"
HF_VERSION="2.8.*"
MODEL="Qwen/Qwen3-4B-Instruct-2507"

DEPS_DIR="$REPO_ROOT/deps"
NPU_DIR="$DEPS_DIR/npu"
GPU_DIR="$DEPS_DIR/gpu-rt"
LOADER_DEB_DIR="$DEPS_DIR/libze"
VENV="$REPO_ROOT/.venv/xpu"
MODEL_DIR="$REPO_ROOT/models/qwen3-4b-orig"

RELOGIN=0
NPU_INSTALLED=0
STEP="initialization"

LOADER_VERSION="1.28.2-1~24.04~ppa1"
LOADER_DEB="$LOADER_DEB_DIR/libze1_${LOADER_VERSION}_amd64.deb"
LOADER_URL="https://snapshot.ppa.launchpadcontent.net/kobuk-team/intel-graphics/ubuntu/20260606T100000Z/pool/main/l/level-zero-loader/libze1_${LOADER_VERSION}_amd64.deb"

trap 'echo "[ERROR] $STEP failed (line $LINENO)" >&2' ERR

opt_out_telemetry() {
    local opt_out_bin="$VENV/bin/opt_in_out"
    local consent_file="$HOME/intel/openvino_telemetry"

    if [[ ! -x "$opt_out_bin" ]]; then
        echo "opt_in_out not found or not executable: $opt_out_bin" >&2
        return 1
    fi
    "$opt_out_bin" --opt_out >/dev/null
    if [[ ! -f "$consent_file" || "$(cat "$consent_file")" != "0" ]]; then
        echo "OpenVINO telemetry opt-out failed ($consent_file)" >&2
        return 1
    fi
}

STEP="1/8 render group"
echo -n "[1/8] render group ... "
if id -nG "$USER" | grep -qw render; then
    echo "skipped"
else
    sudo usermod -aG render "$USER"
    RELOGIN=1
    echo "ok"
fi

STEP="2/8 Level Zero loader"
echo -n "[2/8] level zero loader: "
CURRENT_VERSION=$(dpkg-query -W -f='${Version}' libze1 2>/dev/null || true)
if [[ -n "$CURRENT_VERSION" ]] && dpkg --compare-versions "$CURRENT_VERSION" ge "$LOADER_VERSION"; then
    echo "skipped ($CURRENT_VERSION)"
else
    mkdir -p "$LOADER_DEB_DIR"
    if [[ ! -f "$LOADER_DEB" ]]; then
        TMP_DEB=$(mktemp "$LOADER_DEB_DIR/.loader.XXXXXX")
        wget -q -O "$TMP_DEB" "$LOADER_URL"
        mv "$TMP_DEB" "$LOADER_DEB"
    fi
    echo -n "${CURRENT_VERSION:-not installed} -> $LOADER_VERSION"
    sudo dpkg -i "$LOADER_DEB" >/dev/null
    echo " ok"
fi

STEP="3/8 NPU driver"
echo -n "[3/8] NPU driver ... "
mkdir -p "$NPU_DIR"
ARCHIVE="$NPU_DIR/linux-npu-driver.tar.gz"
if dpkg-query -W -f='${Version}' intel-level-zero-npu 2>/dev/null | grep -q .; then
    echo "skipped"
else
    if [[ ! -f "$ARCHIVE" ]]; then
        TMP_ARCHIVE=$(mktemp "$NPU_DIR/.npu.XXXXXX")
        wget -q -O "$TMP_ARCHIVE" "$NPU_URL"
        mv "$TMP_ARCHIVE" "$ARCHIVE"
    fi
    tar -xf "$ARCHIVE" -C "$NPU_DIR"
    sudo apt-get install -y "$NPU_DIR"/intel-*.deb >/dev/null
    NPU_INSTALLED=1
    echo "ok"
fi

STEP="4/8 GPU runtime"
echo -n "[4/8] GPU runtime ... "
mkdir -p "$GPU_DIR"
FILES=(
    "intel-igc-core-2_${IGC_VERSION}+22051_amd64.deb"
    "intel-igc-opencl-2_${IGC_VERSION}+22051_amd64.deb"
    "intel-opencl-icd_${GPU_VERSION}-0_amd64.deb"
    "libze-intel-gpu1_${GPU_VERSION}-0_amd64.deb"
    "libigdgmm12_22.10.0_amd64.deb"
    "intel-ocloc_${GPU_VERSION}-0_amd64.deb"
)
URLS=("$IGC_URL" "$IGC_URL" "$GPU_URL" "$GPU_URL" "$GPU_URL" "$GPU_URL")
if dpkg-query -W -f='${Version}' intel-opencl-icd 2>/dev/null | grep -q "$GPU_VERSION"; then
    echo "skipped"
else
    for i in "${!FILES[@]}"; do
        TARGET="$GPU_DIR/${FILES[$i]}"
        if [[ ! -f "$TARGET" ]]; then
            TMP_FILE=$(mktemp "$GPU_DIR/.gpu.XXXXXX")
            wget -q -O "$TMP_FILE" "${URLS[$i]}/${FILES[$i]}"
            mv "$TMP_FILE" "$TARGET"
        fi
    done
    sudo apt-get install -y "$GPU_DIR"/*.deb >/dev/null
    echo "ok"
fi

STEP="5/8 NPU module"
echo -n "[5/8] NPU module ... "
if (( NPU_INSTALLED )); then
    sudo modprobe -r intel_vpu
    sudo modprobe intel_vpu
    echo "ok"
else
    echo "skipped"
fi

STEP="6/8 Python environment"
echo -n "[6/8] Python environment ... "
mkdir -p "$(dirname "$VENV")"
[[ -d "$VENV" ]] || python3 -m venv "$VENV"
if "$VENV/bin/pip" show openvino-genai 2>/dev/null | grep 'Version: 2026.4' >/dev/null &&
   "$VENV/bin/pip" show huggingface_hub 2>/dev/null | grep 'Version: 2.8' >/dev/null; then
    opt_out_telemetry
    echo "skipped"
else
    "$VENV/bin/pip" install "openvino-genai==$OV_VERSION" "huggingface_hub==$HF_VERSION"
    opt_out_telemetry
    echo "ok"
fi

STEP="7/8 model"
echo -n "[7/8] model ... "
if [[ -f "$MODEL_DIR/config.json" &&
      -f "$MODEL_DIR/.download-complete" ]]; then
    echo "skipped"
else
    mkdir -p "$MODEL_DIR"
    rm -f "$MODEL_DIR/.download-complete"
    "$VENV/bin/hf" download "$MODEL" --local-dir "$MODEL_DIR"
    touch "$MODEL_DIR/.download-complete"
    echo "ok"
fi

STEP="8/8 devices"
echo -n "[8/8] devices: "
"$VENV/bin/python" -c \
'import openvino as ov; c=ov.Core(); print(", ".join(c.available_devices))'

if (( RELOGIN )); then
    echo "Log out required: sudo loginctl terminate-user $USER"
fi
