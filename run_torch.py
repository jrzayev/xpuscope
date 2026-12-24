# Created by Javid Rzayev

import time
import argparse
import torch
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.generation.streamers import BaseStreamer

class TokenTimer(BaseStreamer):
    def __init__(self):
        self.times = []

    def put(self, value):
        self.times.append(time.monotonic_ns())

    def end(self):
        pass

def benchmark(device, message, repeat_count, model_path, dtype):
    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32
    }

    start = time.monotonic_ns()

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype_map[dtype],
        local_files_only=True
    ).to(device)
    model.eval()

    if device == "xpu":
        torch.xpu.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()

    load_time = time.monotonic_ns() - start

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    data = []

    for _ in range(repeat_count):
        timer = TokenTimer()
        start = time.monotonic_ns()

        with torch.inference_mode():
            result = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                streamer=timer
            )

        first, last = timer.times[1], timer.times[-1]
        generated = len(timer.times) - 1

        first_token = (first - start) / 1_000_000
        throughput = (generated - 1) / ((last - first) / 1_000_000_000) if generated > 1 else 0

        answer = tokenizer.decode(
            result[0][inputs.input_ids.shape[-1]:],
            skip_special_tokens=True
        )

        data.append((first_token, throughput, answer))

    return {
        "load_time": load_time,
        "data": data
    }


def print_results(res):
    print("now =", datetime.now())

    print(f"load: {res['load_time'] / 1_000_000_000:.2f} s")

    for i, (first_token, throughput, _) in enumerate(res["data"], start=1):
        print(f"run {i}: first token {first_token:.0f} ms, throughput {throughput:.1f} tok/s")

    print(f"answer: {res['data'][-1][2]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A simple command-line application.")
    parser.add_argument('-d', '--device', required=True, choices=["xpu", "cpu", "cuda"],
        help="Select device (xpu, cpu or cuda)")
    parser.add_argument('-m', '--message', required=True, help="Your message")
    parser.add_argument('-rc', '--repeat_count', default=1, type=int,
        help="Count repeating generation (default 1)")
    parser.add_argument('-mp', '--model_path', required=True, help="Model full path")
    parser.add_argument('-dt', '--dtype', default="bf16", choices=["bf16", "fp16", "fp32"],
        help="bf16, fp16 or fp32 (default bf16)")

    args = parser.parse_args()
    res = benchmark(args.device, args.message, args.repeat_count, args.model_path, args.dtype)
    print_results(res)
