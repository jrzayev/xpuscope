# xpuscope

LLM inference on every accelerator of one machine (CPU, Intel iGPU, Intel NPU, and NVIDIA GPU in the cloud), and eBPF tools that show what the kernel drivers do while the model runs.

Work in progress. So far: the inference side on an Intel Core Ultra machine (a model quantized from its original weights, measured on CPU, GPU and NPU with OpenVINO and on CPU and GPU with PyTorch) and on an NVIDIA L4 in Google Cloud, bpftrace tools for the `i915`, `xe` and `intel_vpu` drivers, and a CPU-to-GPU flamegraph for CUDA programs.

## Tested on

| | |
|---|---|
| CPU | Intel Core Ultra 7 265 (Arrow Lake) |
| iGPU | Arrow Lake-S Intel Graphics (`8086:7d67`), `i915` driver |
| NPU | Arrow Lake NPU (`8086:ad1d`, 37xx generation), `intel_vpu` driver |
| RAM | 2 x 16 GB DDR5-5600, two channels |
| OS | Debian 13 (trixie), kernel 6.12 |
| NVIDIA | L4 24 GB on Google Cloud (`g2-standard-8`), driver 580.196, CUDA 12.9, Ubuntu 24.04, kernel 7.0 |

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

### NVIDIA GPU in the cloud

`terraform/` describes one VM with an NVIDIA L4 on Google Cloud. The image already contains the NVIDIA driver and CUDA.

```bash
cd terraform
cat > terraform.tfvars <<'EOF'
project = "your-project-id"
region  = "us-east1"
zone    = "us-east1-c"
EOF
terraform init
terraform apply
gcloud compute ssh gpu --zone us-east1-c
```

- The project needs a paid billing account and a GPU quota of 1 in two places: `GPUS_ALL_REGIONS` and `NVIDIA_L4_GPUS` of the region.
- **A quota is not a reservation.** If the zone has no free L4, `apply` fails with `does not have enough resources available`. Change `region` and `zone` and try again. It took 16 zones to find a free one.
- The VM stops by itself after 5 hours (`max_run_duration`), so a forgotten machine does not cost GPU money overnight. The disk stays until `terraform destroy`.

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

On NVIDIA the script is the same, with the default PyTorch build and `-d cuda`. `scripts/install.sh` is for the Intel machine only, so the model is downloaded separately:

```bash
python3 -m venv .venv/torch
.venv/torch/bin/pip install torch transformers accelerate
.venv/torch/bin/hf download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/qwen3-4b-orig
.venv/torch/bin/python3 run_torch.py -d cuda -m "What is OpenVINO?" -rc 3 -mp models/qwen3-4b-orig --dtype bf16
```

| Flag | Meaning |
|---|---|
| `-d`, `--device` | `run.py`: `CPU`, `GPU` or `NPU`; `run_torch.py`: `cpu`, `xpu` or `cuda` |
| `-m`, `--message` | the prompt |
| `-rc`, `--repeat_count` | how many times to generate in the same process (default 1) |
| `-mp`, `--model_path` | path to the model folder |
| `-pl`, `--max_prompt_len` | `run.py` on the NPU only: the length the prompt is padded to (OpenVINO default 1024) |
| `-dt`, `--dtype` | `run_torch.py` only: `bf16`, `fp16` or `fp32` (default `bf16`) |
| `-e`, `--energy` | `run.py` only: also print joules, watts and joules per token |
| `-lp`, `--low_power` | `run.py` on the GPU only: the CPU sleeps while it waits for the GPU (`GPU_QUEUE_THROTTLE=LOW`) |

The model is loaded once, then each run generates up to 100 tokens.

```
load: 2.80 s
run 1: first token 150 ms, throughput 21.3 tok/s
run 2: first token 135 ms, throughput 21.4 tok/s
run 3: first token 134 ms, throughput 21.4 tok/s
```

`-e` reads the energy counter of the processor (RAPL), which only root can read by default. This opens it until the next reboot:

```bash
sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj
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

After one 100-token answer it reports 3.5 GB of GPU buffers for a 2.3 GB model, and all the work on the compute engine. `gem_sizes.bt` below shows where the extra memory goes.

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
| NVIDIA L4 | bf16 | 4.55 s | 530 ms | 56 ms | 19.0 tok/s |

What this shows:

- **Compile caches matter.** The GPU compute runtime keeps compiled kernels in `~/.cache/neo_compiler_cache`, the NPU driver keeps compiled models in `~/.cache/ze_intel_npu_cache`. The second load is roughly 2 to 3 times faster.
- **PyTorch compiles GPU kernels on first use**, not during load. The first fp16 run spent about 36 s on that before the first token.
- **CPU** pays for its first run only. Measure at least two runs in one process.
- **NPU** keeps a ~2.6 s first token on every run. It runs with fixed shapes, so the prompt is padded to a fixed length and prefill always processes all of it. With a shorter limit the first token drops to 0.3 s, see [Why the first token is slow](#why-the-first-token-is-slow-on-the-npu). It is the slowest here, but it needs the least energy per token, see [Energy per answer](#energy-per-answer).
- **The best INT4 variant depends on the device.** On the NPU, group-wise raises the first token from 2.6 s to 4.8 s, so channel-wise is the better choice there. The asymmetric model is the fastest on the GPU and the slowest on the CPU. Answer quality was not compared.
- **INT4 with OpenVINO is about 5 times faster than the original in PyTorch on the same CPU.** The weights read for every token are about 3.5 times smaller.
- **PyTorch is slow on this iGPU**: slower than on the CPU, and equally slow with bf16 and fp16, so the data type is not the reason. OpenVINO reaches 21 tok/s on the same GPU. See [PyTorch and OpenVINO on the same GPU](#pytorch-and-openvino-on-the-same-gpu).
- **The L4 is 5 times faster than the CPU here, but it is idle a third of the time.** While PyTorch generates, `nvidia-smi` shows 68% utilization at the maximum clock and 66 to 68 W of 72 W, so the power limit is not the reason. Without the gaps the same work would give about 27 tok/s. The memory bandwidth (300 GB/s for 8 GB of weights per token) allows about 37 tok/s. The GPU probably waits for Python to launch the next operation; this is not verified yet.

### Energy per answer

One 100-token answer, INT4 channel-wise. The energy is that of the whole processor package (CPU, iGPU and NPU), without the RAM modules and the power supply. The idle desktop takes 8.8 W; the last column is the energy above that.

| Device | power | energy per answer | above idle, per token |
|---|---|---|---|
| CPU | 82 W | 400 J | 3.56 J |
| GPU | 24 W | 116 J | 0.73 J |
| NPU, default prompt length | 15 W | 141 J | 0.56 J |
| NPU, `-pl 128` | 14 W | 102 J | 0.37 J |

- **CPU and GPU have the same speed, but the CPU needs 3.5 times the energy.** Tokens per second alone do not show this.
- **The NPU needs the least energy, but only with a short prompt length.** With the default of 1024 it spends 2.6 s on padding and loses to the GPU.
- A third of what the GPU run adds to the idle power is CPU cores that wait for the GPU. See [Waiting in a loop costs energy](#waiting-in-a-loop-costs-energy).

### Memory bandwidth

Measured with the counters of the memory controller, for all devices together:

```bash
sudo perf stat -a -e uncore_imc_free_running/data_read/,uncore_imc_free_running/data_write/ sleep 10
```

| | read from RAM | throughput |
|---|---|---|
| idle desktop | 2.9 GB/s | |
| GPU | 50.1 GB/s | ~21 tok/s |
| GPU and CPU at the same time | 69.9 GB/s | GPU ~17, CPU ~13 tok/s |

- **The model reads its weights once per token and almost nothing else.** Tokens per second times the size of the weights gives 47 GB/s, the counters show 47.2 GB/s above idle.
- **The GPU alone does not use up the RAM bandwidth.** The two modules can deliver 89.6 GB/s in theory, and with a second model running the total rises to 70 GB/s. What limits a single device is still open.

## eBPF tools

bpftrace scripts for the `i915`, `xe` and `intel_vpu` drivers and for CUDA programs. They run until `Ctrl-C`. The Intel scripts work on a stock Debian kernel. `CONFIG_DRM_I915_LOW_LEVEL_TRACEPOINTS` is not needed, and it would not help to separate waiting from work: on a kernel built with it, `i915_request_in` fires for every job, but `i915_request_out` never does on this GPU.

| Script | Driver | Question it answers |
|---|---|---|
| `bpftrace/intel_i915.bt` | `i915` | Which process sends jobs to the GPU, how many, and how long each takes from submission to completion |
| `bpftrace/gem_sizes.bt` | `i915` | Which GPU buffers `ovms` holds, by size |
| `bpftrace/i915_wait.bt` | `i915` | How long each process sleeps in the kernel while it waits for the GPU |
| `bpftrace/drm_vblank.bt` | any | How regular the vblank signal of each monitor is |
| `bpftrace/drm_scheduler.bt` | `xe` | How long each job waits in the kernel queue, and how long it is on the GPU (graphics only, see below) |
| `bpftrace/xe_wait.bt` | `xe` | How long each process waits for GPU results |
| `bpftrace/trace_npu.bt` | `intel_vpu` | Which driver functions are called most often |
| `bpftrace/npu_wait.bt` | `intel_vpu` | How long each process spends submitting NPU jobs and waiting for them |
| `cuda/cuda.bt` | CUDA | Which code path of the program uses the GPU, and for how long |
| `cuda/nvidia.bt` | `nvidia` | How many CUDA kernel launches, driver ioctls and GPU interrupts happen every second |

```bash
sudo bpftrace bpftrace/intel_i915.bt
```

### GPU jobs per process

One 100-token answer from the inference server, with a normal desktop running next to it:

```
@lat_us[gnome-shell, 8870]: count 407, average 1601, total 651759
@lat_us[terminator-rs, 9520]: count 198, average 4171, total 825948
@lat_us[chrome, 9905]: count 571, average 19184, total 10954084
@lat_us[ovms, 73574]: count 100, average 41933, total 4193382
```

- The LLM sends one job per token, about 42 ms each. The total, 4.2 s, is the time of the answer.
- **The number of jobs is not the load.** The terminal sends twice as many jobs as the LLM and needs a fifth of the time.
- **Latency is waiting plus work.** Chrome has the largest total, but `fdinfo` shows only 1.5 s of real render time in 10 s, so its jobs mostly wait. The time from submission to completion cannot tell the two apart; `fdinfo` counts only the work.
- The `gpu_scheduler` tracepoints stay silent: `i915` does not use the DRM scheduler. On this GPU the GuC firmware decides the order of the jobs.

The script pairs `i915_request_add` with `dma_fence_signaled` by fence context and sequence number. `i915_request_retire` is not used as the end of a job, because the driver may retire a request long after the GPU has finished it.

### GPU buffers of the inference server

After loading a 2.28 GB model, `ovms` holds 3.47 GB of buffers. The buffer sizes match the matrices of the model, so the extra 1.19 GB can be named:

| What | Size |
|---|---|
| second buffers with weights, for 10 of the 36 layers | 0.50 GB |
| second copy of the embedding table, which the file stores once | 0.39 GB |
| 80 buffers of 2 MiB, probably runtime pools | 0.17 GB |
| size rounding and small buffers | 0.12 GB |

Why exactly 10 layers have a second buffer is not known yet.

### PyTorch and OpenVINO on the same GPU

| | OpenVINO INT4 | PyTorch bf16 |
|---|---|---|
| jobs per token | 1 | ~480 |
| throughput | ~21 tok/s | ~1.2 tok/s |

PyTorch submits every operation separately, but this is not the main reason it is slow: the GPU is busy about 90% of the time. The time goes into the computation itself. oneDNN runs 253 matrix multiplications per token with its optimized `jit:gemm` implementation, not a reference fallback. Why they are slow here is still open.

### Waiting in a loop costs energy

While the GPU computes a token, the program waits for about 42 ms. By default it spends most of this time in a loop on the CPU. `i915_wait.bt` measures how long it really sleeps, in `i915_gem_wait_ioctl`, for three 100-token answers:

| | default | `-lp` |
|---|---|---|
| sleeping in the kernel, total | 4.1 s | 12.6 s |
| sleeping, per token | ~14 ms | ~42 ms |

`-lp` sets the OpenVINO option `GPU_QUEUE_THROTTLE` to `LOW`, and the thread goes to sleep at once. The effect, average of nine answers:

| | default | `-lp` |
|---|---|---|
| CPU cores | 6.2 W | 2.3 W |
| whole processor | 24.1 W | 20.3 W |
| energy per answer | 119 J | 103 J |
| throughput | 20.8 tok/s | 20.6 tok/s |

**14% less energy at the same speed.** A loop is useful when the wait takes microseconds; here it takes tens of milliseconds. The power of the parts comes from `perf stat -a -e power/energy-pkg/,power/energy-cores/,power/energy-gpu/`.

### Does the LLM disturb the desktop?

`vkcube` for 10 seconds on a 60 Hz monitor, counting new frames with the `intel_pipe_update_end` tracepoint:

| | new frames |
|---|---|
| without LLM | 599 |
| LLM generating | 597 |

No visible effect: the model runs on the compute engine, the desktop on the render engine. A heavy 3D load was not tested. The vblank interval cannot answer this question, because vblank is the clock of the monitor and keeps ticking even when no new frame arrives.

### The same GPU with the `xe` driver

`xe` is the newer Intel GPU driver. To try it for one boot, add these parameters to the `linux` line in GRUB (`7d67` is the device ID of this iGPU):

```
i915.force_probe=!7d67 xe.force_probe=7d67
```

Same kernel, same model, five 100-token answers from the inference server:

| | `i915` | `xe` |
|---|---|---|
| answer, best | 4.66 s | 4.65 s |
| answer, average | 5.06 s | 4.75 s |
| CPU time of the server per answer | 3.63 s | 3.67 s |
| GPU memory | 3.51 GB | 2.84 GB |

The speed is the same within the noise. The memory is not: `xe` needs 0.67 GB less for the same model.

**A scheduler trace misses the LLM.** `xe` uses the DRM scheduler, so its tracepoints work here. For the desktop they give plausible times. For the LLM, `drm_scheduler.bt` reports about 9 us per job, while the driver counts seconds of work on the compute engine. The completion event arrives right after submission: `xe_sched_job_set_error` fires about once per token, which fits the driver marking long-running compute jobs as having no kernel fence. The program waits for the result itself, through `xe_wait_user_fence_ioctl`, and `xe_wait.bt` measures that:

```
@wait_us[ovms, 3945]: count 218, average 9605, total 2094089
```

**Waiting costs CPU.** The server uses about 3.6 s of CPU time for an answer of 4.7 s, although the GPU does the computation. A CPU profile on `i915` puts 270 of 271 samples in one thread, and 204 of them at one address in a loop that also calls `sched_yield`: the thread spins until the GPU is done. On `i915` this can be turned off, see [Waiting in a loop costs energy](#waiting-in-a-loop-costs-energy).

### What the NPU does for one token

The `intel_vpu` driver has no tracepoints in kernel 6.12, so these tools use kernel functions. The path of one job:

| Level | Call |
|---|---|
| Level Zero | `zeCommandQueueExecuteCommandLists` |
| kernel | `ivpu_submit_ioctl`: puts the job into a queue in shared memory and rings a doorbell register |
| Level Zero | `zeFenceHostSynchronize` |
| kernel | `ivpu_bo_wait_ioctl`: sleeps until the job is done |
| NPU | interrupt with an IPC message, `ivpu_ipc_irq_handler` |

For a 100-token answer each of the two Level Zero calls and the two ioctls runs exactly 3800 times:

- **38 jobs per token.** The model has 36 layers, so the NPU gets about one job per layer. OpenVINO sends the GPU the whole model as one job.
- **The round trips are cheap.** The process waits for the NPU 94% of the time; submitting takes 3%.
- One job per token takes 8 to 16 ms, the others mostly 1 to 2 ms. This fits the output layer, which is 389 MB in INT8 against about 50 MB for a normal layer.
- **Creating a buffer is not the expensive part.** `ivpu_bo_create_ioctl` takes about 2 us. The pages are mapped for the NPU when a buffer is first used, in `ivpu_bo_bind`: about 1,430 slow calls out of 170,000 add up to 190 ms. This is most of the difference between the first and the second answer.

### Why the first token is slow on the NPU

Prefill also takes 38 jobs, but about 70 ms each instead of about 2 ms. The prompt here is 14 tokens long; the NPU processes it padded to `MAX_PROMPT_LEN`:

| `MAX_PROMPT_LEN` | first token | throughput |
|---|---|---|
| 1024 (default) | 2573 ms | 14.1 tok/s |
| 256 | 552 ms | 13.9 tok/s |
| 128 | 294 ms | 13.8 tok/s |

```bash
.venv/xpu/bin/python3 run.py -d NPU -m "What is OpenVINO?" -rc 3 -mp models/qwen3-4b-int4-cw -pl 128
```

The generation speed does not change. The price is the maximum length of the prompt, and each length is compiled once: the first load with a new length takes longer.

### CPU-to-GPU flamegraph on NVIDIA

`cudaLaunchKernel` only puts a kernel into a queue and returns, so a CPU profiler does not see how long the GPU works. CUPTI, NVIDIA's profiling library, knows the GPU time but not the CPU stack. `cuda/` joins the two:

| Step | Where | What is stored |
|---|---|---|
| `cudaLaunchKernel` is called | uprobe on `libcudart.so` | the user stack, by thread |
| CUPTI reports the launch | uprobe on `xpu_launch` | the stack, by correlation ID |
| CUPTI reports the finished kernel | uprobe on `xpu_done` | the GPU time, summed by stack and kernel name |

`xpu_launch` and `xpu_done` are empty functions in `cuda/xpu_inject.c`, a small library that CUDA loads by itself through `CUDA_INJECTION64_PATH`. The program is not changed or recompiled. The correlation ID is an argument of both functions, so the match is exact, and the sums are made in the kernel.

![Flamegraph of Qwen3-0.6B on an NVIDIA L4](cuda/qwen.svg)

The program is [`qwen3.cu`](https://github.com/eunomia-bpf/bpf-developer-tutorial/tree/main/src/xpu/flamegraph/qwen3.cu), a plain CUDA implementation of Qwen3-0.6B from the eunomia [GPU flamegraph lesson](https://github.com/eunomia-bpf/bpf-developer-tutorial/tree/main/src/xpu/flamegraph). One answer, 173,992 kernel launches, 9.0 s of GPU time:

- **One launch out of 478 takes a quarter of the GPU time.** The last matrix multiplication of each token computes a score for all 151,936 words of the vocabulary. It takes 6.1 ms. The 196 multiplications inside the layers take 0.09 ms each on average.
- The stacks keep the place of the call (`forward+816`), so the eight `matmul` calls are separate blocks. Added together they are 95% of the GPU time, which hides the expensive one.
- The prompt is not processed as a batch: a prompt token costs the same GPU time as a generated one, about 24 to 25 ms.

Compared with the profiler of the lesson, same machine and same prompt:

| | lesson | `cuda.bt` |
|---|---|---|
| launches reported by CUPTI | 173,992 | 173,992 |
| launches with a CPU stack | 134,715 | 173,992 |
| GPU time with function names | about half of what was matched | all |
| model speed (37.6 tok/s without a profiler) | 37.4 tok/s | 37.4 tok/s |

The lesson's profiler sends every stack to user space and resolves the names one by one. It falls behind, and the script stops it half a second after the program ends, so the rest of the queue is lost without a warning. The launches it did match were matched correctly.

Build the library on the VM:

```bash
cd cuda
gcc -Wall -shared -fPIC -O2 -o libxpu_inject.so xpu_inject.c \
  -I/usr/local/cuda-12.9/include -I/usr/local/cuda-12.9/extras/CUPTI/include \
  -L/usr/local/cuda-12.9/extras/CUPTI/lib64 -lcupti
```

Start the script in one terminal. The path to `libxpu_inject.so` is written inside `cuda.bt`, change it to yours first:

```bash
sudo bpftrace cuda.bt -o stacks.txt
```

Start the CUDA program in another one:

```bash
XPU_HOLD=1 CUDA_INJECTION64_PATH=/path/to/libxpu_inject.so \
  LD_LIBRARY_PATH=/usr/local/cuda-12.9/extras/CUPTI/lib64 \
  ./runcu Qwen3-0.6B-FP32.gguf -q "Explain eBPF" -r 1 -s 42
```

`XPU_HOLD=1` keeps the finished program alive for 30 seconds. Stop bpftrace in this time: it resolves the function names when it prints, and that needs the process. Then draw the graph with `flamegraph.pl` from [FlameGraph](https://github.com/brendangregg/FlameGraph):

```bash
python3 folded.py < stacks.txt > qwen.folded
flamegraph.pl --title "Qwen3-0.6B on NVIDIA L4" --countname us qwen.folded > qwen.svg
```

`@launches` and `@done` in the output must be equal. If they are not, events were lost.

### The kernel does not see CUDA launches

`nvidia.bt` during the same run, without the injection library:

| | kernel launches | `nvidia` ioctls | GPU interrupts |
|---|---|---|---|
| loading the model, about 2 s | 0 | 343 | 0 |
| generating, about 10 s | 173,992 | 1 | 0 |

The driver sets up memory and queues while the program loads. After that the program submits work to the GPU from user space, without a system call. On `i915`, `xe` and `intel_vpu` every job goes through the kernel, so kernel probes are enough there. For CUDA they are not, which is why `cuda.bt` uses uprobes.

There are no interrupts because the CPU does not sleep while it waits: the program used 10.7 s of user CPU time in 11.2 s. The inference server on the Intel GPU behaves the same way.

## Known noise

Every OpenVINO start prints a `hwloc` warning (`intersection without inclusion ... linux:sysfs:cluster`). The hwloc version inside OpenVINO misreads the hybrid Arrow Lake CPU topology and ignores it. It doesn't affect the GPU or NPU. `HWLOC_HIDE_ERRORS=2` hides it.

## Roadmap

- CPU stacks behind device submissions on Intel
- what limits a single device to about 47 GB/s
- GPU and NPU tools in Go with cilium/ebpf
- why the L4 is idle a third of the time with PyTorch
- Prometheus exporter (with energy per token) and Grafana dashboard

## Authorship

All code in this repository was written by me: the idea, the design and the implementation are mine.
The README files were written with the help of Claude AI.
