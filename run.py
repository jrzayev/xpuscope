# Created by Javid Rzayev

import time
import argparse
from datetime import datetime
import openvino_genai as ov_genai


def benchmark(device, message, repeat_count, model_path):
    start = time.monotonic_ns()
    pipe = ov_genai.LLMPipeline(model_path, device)
    end_ns = time.monotonic_ns() - start

    data = []

    for _ in range(repeat_count):
        result = pipe.generate([message], max_new_tokens=100)
        metrics = result.perf_metrics
        data.append((result.texts, metrics.get_ttft().mean, metrics.get_throughput().mean))

    return {
        "load_time": end_ns,
        "data" : data
    }


def print_results(res):
    print("now =", datetime.now())

    print(f"load: {res['load_time'] / 1_000_000_000:.2f} s")

    for i, (_, first_token, throughput) in enumerate(res["data"], start=1):
        print(f"run {i}: first token {first_token:.0f} ms, throughput {throughput:.1f} tok/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A simple command-line application.")
    parser.add_argument('-d', '--device', required=True, choices=["CPU", "GPU", "NPU"],
        help="Select device (CPU, GPU or NPU)")
    parser.add_argument('-m', '--message', required=True, help="Your message")
    parser.add_argument('-rc', '--repeat_count', default=1, type=int,
        help="Count repeating generation (default 1)")
    parser.add_argument('-mp', '--model_path', required=True, help="Model full path")
    args = parser.parse_args()
    res = benchmark(args.device, args.message, args.repeat_count, args.model_path)
    print_results(res)
