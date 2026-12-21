# xpuscope

LLM inference on every accelerator of one machine (CPU, Intel iGPU, Intel NPU, and NVIDIA GPU in the cloud), and eBPF tools that show what the kernel drivers do while the model runs.

Work in progress. This first part sets up the inference side on an Intel Core Ultra machine, quantizes a model from its original weights, and measures it on CPU, GPU and NPU with OpenVINO and on CPU and GPU with PyTorch.

## Tested on

| | |
|---|---|
| CPU | Intel Core Ultra 7 265 (Arrow Lake) |
| iGPU | Arrow Lake-S Intel Graphics (`8086:7d67`), `i915` driver |
| NPU | Arrow Lake NPU (`8086:ad1d`, 37xx generation), `intel_vpu` driver |
| RAM | 2 x 16 GB DDR5-5600, two channels |
| OS | Debian 13 (trixie), kernel 6.12 |

## Setup

```bash
./scripts/install.sh
```

The script can be started from any directory and is safe to run again: every step checks whether it is already done and prints `skipped` if so. It stops at the first error and prints the step that failed.

| Step | What it does |
|---|---|
| 1 | Adds the user to the `render` group. `/dev/accel/accel0` (the NPU) has no ACL for the desktop session, so without this group the NPU is only usable as root |
| 2 | Upgrades the Level Zero loader (`libze1`) to 1.28.2 if the installed one is older |
| 3 | Installs the Intel NPU user-space driver v1.39.1 (`intel-level-zero-npu`, `intel-driver-compiler-npu`, `intel-fw-npu`) |
| 4 | Installs the Intel GPU compute runtime 26.27 with IGC 2.38.2 (OpenCL and Level Zero for the iGPU) |
| 5 | Reloads `intel_vpu` after a fresh NPU install, so the kernel loads the new NPU firmware |
| 6 | Creates `.venv/xpu` with `openvino-genai` 2026.4 and `huggingface_hub`, and turns OpenVINO telemetry off |
| 7 | Downloads the original model to `models/qwen3-4b-orig` (8 GB) |
| 8 | Prints the devices OpenVINO can see |

Expected last line:

```
[8/8] devices: CPU, GPU, NPU
```

If step 1 added the group, log in again (`sudo loginctl terminate-user $USER`). A plain logout may not be enough, because the systemd user manager can outlive it and keep the old groups.

Packages, virtual environments and models stay inside the repository directory and are ignored by git:

| Directory | Content |
|---|---|
| `deps/` | downloaded driver packages |
| `models/` | original and quantized models |
| `.venv/xpu` | OpenVINO GenAI, runs the quantized model |
| `.venv/export` | `optimum-intel` with CPU PyTorch, converts and quantizes the model |
| `.venv/torch` | PyTorch XPU with `transformers`, runs the original model |

The environments are separate on purpose. `optimum-intel` 2.4 needs `torch<2.16`, and installing it next to PyTorch XPU makes pip silently replace the XPU build with the CUDA one.

Notes on the packages:

- Intel ships the NPU driver and the GPU compute runtime as Ubuntu 24.04 packages. They install cleanly on Debian 13. The compute runtime is not in Debian 13 at all, so there is no Debian alternative for step 4.
- Step 4 upgrades Debian's `libigdgmm12` (22.7.2) to Intel's 22.10.0. The VA-API video driver uses the same library.
- Debian's Level Zero loader (`libze1` 1.20.6) is enough for OpenVINO, but not for PyTorch XPU. PyTorch 2.16 needs `zeDeviceGetVectorWidthPropertiesExt`, which the 1.20.6 loader does not export, and `torch.xpu.get_device_properties()` crashes with a segfault (a call through a NULL function pointer). Step 2 installs `libze1` 1.28.2 from the Ubuntu PPA that Intel's NPU driver instructions point to. It replaces the Debian package of the same name.

## Model

[`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), 4.0B parameters, Apache 2.0. The original weights are BF16, 8 GB.

The 37xx NPU only runs symmetrically quantized INT4 models (channel-wise or group-wise), so the model is compressed to INT4, symmetric, channel-wise. The same file runs on all three devices, which keeps the comparison fair.

Create the export environment. `torch` and `torchvision` must both come from the CPU index: the PyPI build of `torchvision` does not load with `torch+cpu`.

```bash
python3 -m venv .venv/export
.venv/export/bin/pip install "torch==2.15.0" torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/export/bin/pip install "optimum-intel[openvino]" "openvino==2026.4.*"
```

Convert and quantize:

```bash
.venv/export/bin/optimum-cli export openvino \
  -m models/qwen3-4b-orig \
  --task text-generation-with-past \
  --weight-format int4 --sym --group-size -1 --ratio 1.0 \
  models/qwen3-4b-int4-cw
```

The result is 2.1 GiB. It is a little more than a quarter of the original because one layer stays in INT8: the token embeddings (151936 x 2560, about 10% of all parameters), which are shared with the output layer.

Two more variants for comparison, INT4 with a separate scale for every 128 weights (group-wise):

| Folder | Options | Size | Runs on |
|---|---|---|---|
| `models/qwen3-4b-int4-cw` | `--sym --group-size -1` | 2.209 GB | CPU, GPU, NPU |
| `models/qwen3-4b-int4-gw` | `--sym --group-size 128` | 2.264 GB | CPU, GPU, NPU |
| `models/qwen3-4b-int4-asym` | `--group-size 128` | 2.278 GB | CPU, GPU |

The asymmetric model does not compile for this NPU. The NPU compiler stops with `Unsupported DynamicDequantizeOp configuration: inElemType=!quant.uniform<u4:f16 ...>, arch=NPU37XX`. This happens in user space, before any job reaches the kernel driver.

## Running

OpenVINO, quantized model:

```bash
.venv/xpu/bin/python3 run.py -d GPU -m "What is OpenVINO?" -rc 3 -mp models/qwen3-4b-int4-cw
```

PyTorch, original model:

```bash
python3 -m venv .venv/torch
.venv/torch/bin/pip install torch --index-url https://download.pytorch.org/whl/xpu
.venv/torch/bin/pip install transformers accelerate
.venv/torch/bin/python3 run_torch.py -d xpu -m "What is OpenVINO?" -rc 3 -mp models/qwen3-4b-orig --dtype bf16
```

| Flag | Meaning |
|---|---|
| `-d`, `--device` | `run.py`: `CPU`, `GPU` or `NPU`; `run_torch.py`: `cpu` or `xpu` |
| `-m`, `--message` | the prompt |
| `-rc`, `--repeat_count` | how many times to generate in the same process (default 1) |
| `-mp`, `--model_path` | path to the model folder |
| `-dt`, `--dtype` | `run_torch.py` only: `bf16`, `fp16` or `fp32` (default `bf16`) |

The model is loaded once, then each run generates up to 100 tokens.

```
load: 2.80 s
run 1: first token 150 ms, throughput 21.3 tok/s
run 2: first token 135 ms, throughput 21.4 tok/s
run 3: first token 134 ms, throughput 21.4 tok/s
```

## Inference server

[OpenVINO Model Server](https://github.com/openvinotoolkit/model_server) keeps the model loaded and answers over an OpenAI-compatible HTTP API.

```bash
wget -P deps/ovms https://github.com/openvinotoolkit/model_server/releases/download/v2026.4.1/ovms_ubuntu24_2026.4.1_python_off.tar.gz
tar -xzf deps/ovms/ovms_ubuntu24_2026.4.1_python_off.tar.gz -C deps/ovms
```

Start it on the GPU. It listens on localhost only:

```bash
LD_LIBRARY_PATH=deps/ovms/ovms/lib deps/ovms/ovms/bin/ovms \
  --model_path models/qwen3-4b-int4-asym --model_name qwen3-4b \
  --task text_generation --target_device GPU \
  --rest_bind_address 127.0.0.1 --rest_port 8000
```

Ask it something:

```bash
curl -s http://127.0.0.1:8000/v3/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"What is OpenVINO?"}],"max_tokens":100,"temperature":0}' \
  | python3 -m json.tool
```

GPU memory and engine time of the server, as counted by the `i915` driver:

```bash
grep -hE 'drm-(driver|total|resident|engine)' /proc/$(pgrep -x ovms)/fdinfo/* | sort -u
```

After one 100-token answer it reports 3.5 GB of GPU buffers for a 2.3 GB model, and all the work on the compute engine.

## Results

Prompt "What is OpenVINO?", 100 tokens, compile caches warm unless noted.

OpenVINO, INT4 channel-wise:

| Device | load (cold cache) | first token, run 1 | first token, run 2 | throughput |
|---|---|---|---|---|
| CPU | 0.87 s | 2828 ms | 137 ms | ~20 tok/s |
| GPU | 2.78 s (4.84 s) | 149 ms | 136 ms | ~21 tok/s |
| NPU | 2.30 s (6.54 s) | 2932 ms | 2575 ms | ~14 tok/s |

Throughput of the three INT4 variants:

| Device | channel-wise | group-wise 128 | asymmetric 128 |
|---|---|---|---|
| CPU | ~20 tok/s | ~19 tok/s | ~15 tok/s |
| GPU | ~21 tok/s | ~21 tok/s | ~23 tok/s |
| NPU | ~14 tok/s | ~13 tok/s | does not compile |

PyTorch, original weights:

| Device | dtype | load | first token, run 1 | first token, run 2 | throughput |
|---|---|---|---|---|---|
| CPU | bf16 | 0.93 s | 1638 ms | 223 ms | 3.9 tok/s |
| iGPU | bf16 | 4.99 s | 1979 ms | 844 ms | 1.2 tok/s |
| iGPU | fp16 | 3.17 s | 36657 ms (kernels not cached yet) | 981 ms | 1.2 tok/s |

What this shows:

- **Compile caches matter.** The GPU compute runtime keeps compiled kernels in `~/.cache/neo_compiler_cache`, the NPU driver keeps compiled models in `~/.cache/ze_intel_npu_cache`. The second load is roughly 2 to 3 times faster.
- **PyTorch compiles GPU kernels on first use**, not during load. The first fp16 run spent about 36 s on that before the first token.
- **CPU** pays for its first run only. Measure at least two runs in one process.
- **NPU** keeps a ~2.6 s first token on every run. It runs with fixed shapes, so the prompt is padded to a fixed length and prefill always processes all of it. It is the slowest here, but these numbers show speed only: energy per token is not measured yet.
- **The best INT4 variant depends on the device.** On the NPU, group-wise raises the first token from 2.6 s to 4.8 s, so channel-wise is the better choice there. The asymmetric model is the fastest on the GPU and the slowest on the CPU. Answer quality was not compared.
- **INT4 with OpenVINO is about 5 times faster than the original in PyTorch on the same CPU.** The weights read for every token are about 3.5 times smaller.
- **PyTorch is slow on this iGPU**: slower than on the CPU, and equally slow with bf16 and fp16, so the data type is not the reason. OpenVINO reaches 21 tok/s on the same GPU. The cause is still open.

## Known noise

Every OpenVINO start prints a `hwloc` warning (`intersection without inclusion ... linux:sysfs:cluster`). The hwloc version inside OpenVINO misreads the hybrid Arrow Lake CPU topology and ignores it. It doesn't affect the GPU or NPU. `HWLOC_HIDE_ERRORS=2` hides it.

## Roadmap

- eBPF tools: GPU jobs per process (i915 / xe), NPU activity (`intel_vpu`), CPU stacks behind device submissions
- energy per token (RAPL) and memory bandwidth during inference
- NVIDIA in the cloud: CPU-to-GPU flamegraph (uprobe + CUPTI)
- Prometheus exporter and Grafana dashboard

## Authorship

All code in this repository was written by me and is still evolving, so you may run into a bug or two. The README files were written with the help of Claude AI, to present the information accurately and in correct English.
