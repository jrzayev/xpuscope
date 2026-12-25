# Created by Javid Rzayev

import time
import argparse
from datetime import datetime
import openvino_genai as ov_genai


def read_energy():
    with open("/sys/class/powercap/intel-rapl:0/energy_uj", "r") as f:
        return int(f.read())


def read_max_energy_range():
    with open("/sys/class/powercap/intel-rapl:0/max_energy_range_uj", "r") as f:
        return int(f.read())


def benchmark(device, message, repeat_count, model_path, max_prompt_len, energy, low_power):
    start = time.monotonic_ns()
    if max_prompt_len > 0 and low_power:
        pipe = ov_genai.LLMPipeline(model_path, device, MAX_PROMPT_LEN=max_prompt_len, GPU_QUEUE_THROTTLE="LOW")
    elif max_prompt_len > 0:
        pipe = ov_genai.LLMPipeline(model_path, device, MAX_PROMPT_LEN=max_prompt_len)
    elif low_power:
        pipe = ov_genai.LLMPipeline(model_path, device, GPU_QUEUE_THROTTLE="LOW")
    else:
        pipe = ov_genai.LLMPipeline(model_path, device)


    end_ns = time.monotonic_ns() - start

    data = []

    for _ in range(repeat_count):
        joules = 0.0
        watts = 0.0
        joules_per_token = 0.0
        energy_before = 0
        energy_after = 0
        time_before = 0.0
        time_after = 0.0

        if energy:
            energy_before = read_energy()
            time_before = time.monotonic()

        result = pipe.generate([message], max_new_tokens=100)

        if energy:
            time_after = time.monotonic()
            energy_after = read_energy()

            energy_diff = energy_after - energy_before

            if energy_after < energy_before:
                energy_diff += read_max_energy_range()

            joules = energy_diff / 1_000_000
            seconds = time_after - time_before
            watts = joules / seconds

            tokens = result.perf_metrics.get_num_generated_tokens()
            joules_per_token = joules / tokens if tokens > 0 else 0

        metrics = result.perf_metrics

        data.append((result.texts, metrics.get_ttft().mean, metrics.get_throughput().mean,
            joules, watts, joules_per_token))

    return {
        "load_time": end_ns,
        "data" : data,
        "energy": energy
    }


def print_results(res):
    print("now =", datetime.now())

    print(f"load: {res['load_time'] / 1_000_000_000:.2f} s")

    for i, (_, first_token, throughput, joules, watts, joules_per_token) in enumerate(res["data"], start=1):
        output = f"run {i}: first token {first_token:.0f} ms, throughput {throughput:.1f} tok/s"

        if res["energy"]:
            output += (
                f", energy {joules:.4f} J"
                f", power {watts:.2f} W"
                f", energy/token {joules_per_token:.6f} J"
            )

        print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A simple command-line application.")
    parser.add_argument('-d', '--device', required=True, choices=["CPU", "GPU", "NPU"],
        help="Select device (CPU, GPU or NPU)")
    parser.add_argument('-m', '--message', required=True, help="Your message")
    parser.add_argument('-rc', '--repeat_count', default=1, type=int,
        help="Count repeating generation (default 1)")
    parser.add_argument('-mp', '--model_path', required=True, help="Model full path")
    parser.add_argument('-pl', '--max_prompt_len', default=0, type=int, help="Max prompt length")
    parser.add_argument('-e', '--energy', action="store_true", help="Enable calc energy")
    parser.add_argument('-lp', '--low_power', action="store_true", help="Enable use low power")
    args = parser.parse_args()
    res = benchmark(args.device, args.message,
        args.repeat_count, args.model_path, args.max_prompt_len, args.energy, args.low_power)
    print_results(res)
