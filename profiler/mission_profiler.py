#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mission_profiler.py
Engineering bench: LLM engine telemetry via torch.profiler

What it does:
- Loads a lightweight LLM (default: gpt2).
- Runs multiple prompts (short/medium/long).
- For each run:
    * Phases: tokenize, prefill::ttft (first token) and decode::steady (N tokens)
    * Writes trace in TensorBoard-readable format (PyTorch Profiler).
    * Prints summary: tokenize, TTFT, actual tokens, ms/token, tok/s, peak RSS, top ops.

Usage:
    python profiler/mission_profiler.py --model gpt2 --tokens 32
    tensorboard --logdir ./traces

In TensorBoard:
    PYTORCH_PROFILER tab → select short/medium/long and view Trace/Operator.
"""

import argparse
import os
import random
import time
from dataclasses import dataclass
from typing import List

import psutil
import torch
from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function,
    tensorboard_trace_handler,
)
from transformers import AutoTokenizer, AutoModelForCausalLM


# -----------------------------
# Utilities
# -----------------------------
def pick_device(user_device: str = "auto") -> str:
    """auto → mps>cuda>cpu; can explicitly set cpu/mps/cuda."""
    if user_device == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if user_device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but not available — falling back to CPU.")
        return "cpu"
    return user_device


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024**2)


@dataclass
class TrialConfig:
    tag: str
    text: str
    max_new_tokens: int


@dataclass
class TrialReport:
    tag: str
    device: str
    model_name: str
    prompt_len: int
    ttft_ms: float
    steady_ms: float
    actual_tokens: int
    ms_per_token: float
    tokens_per_sec: float
    peak_rss_mb: float
    trace_dir: str
    tokenize_ms: float


# -----------------------------
# Main profiling run
# -----------------------------
def run_trial(
    model,
    tokenizer,
    device: str,
    trial: TrialConfig,
    base_trace_dir: str,
    include_cuda_activity: bool = False,
) -> TrialReport:
    trace_dir = os.path.join(base_trace_dir, trial.tag)
    os.makedirs(trace_dir, exist_ok=True)

    activities = [ProfilerActivity.CPU]
    if include_cuda_activity and torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    start_rss = rss_mb()

    print(f"\n=== TRIAL: {trial.tag} ===")
    print(f"device={device} | tokens={trial.max_new_tokens}")
    print(f"prompt: {trial.text[:80]}{'...' if len(trial.text) > 80 else ''}")

    t_ttft_ms = 0.0
    t_decode_ms = 0.0
    tokenize_ms = 0.0
    actual_tokens = 0
    prompt_len = 0

    with torch.no_grad():
        with profile(
            activities=activities,
            on_trace_ready=tensorboard_trace_handler(trace_dir),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        ) as prof:
            # 1) Tokenization — timed and marked as a separate phase
            t0 = time.perf_counter()
            with record_function("tokenize"):
                enc = tokenizer(trial.text, return_tensors="pt")
            tokenize_ms = (time.perf_counter() - t0) * 1000.0

            inputs = {k: v.to(device) for k, v in enc.items()}
            prompt_len = int(inputs["input_ids"].shape[-1])

            # 2) PREFILL / TTFT (separate generate run)
            with record_function("prefill::ttft"):
                t0 = time.perf_counter()
                _ = model.generate(
                    **inputs,
                    max_new_tokens=1,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                t_ttft_ms = (time.perf_counter() - t0) * 1000.0

            # 3) DECODE / STEADY (end-to-end N-token run)
            with record_function("decode::steady"):
                t0 = time.perf_counter()
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=trial.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    return_dict_in_generate=False,
                )
                t_decode_ms = (time.perf_counter() - t0) * 1000.0

                if isinstance(out_ids, torch.Tensor):
                    actual_tokens = int(out_ids.shape[-1] - prompt_len)
                else:
                    try:
                        # HF generate outputs can be ModelOutput with .sequences
                        actual_tokens = int(out_ids.sequences.shape[-1] - prompt_len)  # type: ignore[attr-defined]
                    except Exception:
                        actual_tokens = trial.max_new_tokens

        # TOP OPS
        sort_key = "cuda_time_total" if (ProfilerActivity.CUDA in activities) else "cpu_time_total"
        print("\n--- TOP OPS ---")
        print(prof.key_averages().table(sort_by=sort_key, row_limit=20))

    ms_per_token = (t_decode_ms / actual_tokens) if actual_tokens > 0 else float("nan")
    tokens_per_sec = 1000.0 / ms_per_token if ms_per_token > 0 else 0.0
    peak_rss = rss_mb()

    report = TrialReport(
        tag=trial.tag,
        device=device,
        model_name=getattr(model, "name_or_path", "model"),
        prompt_len=prompt_len,
        ttft_ms=t_ttft_ms,
        steady_ms=t_decode_ms,
        actual_tokens=actual_tokens,
        ms_per_token=ms_per_token,
        tokens_per_sec=tokens_per_sec,
        peak_rss_mb=peak_rss,
        trace_dir=trace_dir,
        tokenize_ms=tokenize_ms,
    )

    print("\n--- TRIAL SUMMARY ---")
    print(
        f"[{report.tag}] device={report.device} | prompt_len={report.prompt_len} "
        f"| tokenize={report.tokenize_ms:.1f} ms "
        f"| TTFT={report.ttft_ms:.1f} ms | steady={report.steady_ms:.1f} ms "
        f"({report.ms_per_token:.2f} ms/token, {report.tokens_per_sec:.1f} tok/s, "
        f"actual_tokens={report.actual_tokens}) | peakRSS≈{report.peak_rss_mb:.1f} MB"
    )
    print(f"TensorBoard dir: {report.trace_dir}")

    return report


# -----------------------------
# Entry point
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="LLM telemetry mission via torch.profiler")
    parser.add_argument(
        "--model",
        type=str,
        default="gpt2",
        help="HF model name (e.g. gpt2, sshleifer/tiny-gpt2)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Device to use",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=32,
        help="Number of new tokens to generate in steady phase",
    )
    parser.add_argument(
        "--compile",
        type=int,
        default=0,
        help="Try torch.compile optimization (1/0)",
    )
    parser.add_argument(
        "--cuda_activity",
        type=int,
        default=0,
        help="Include CUDA activities in profiler (1/0)",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="./traces",
        help="Directory for profiler logs",
    )
    args = parser.parse_args()

    random.seed(0)
    torch.manual_seed(0)

    device = pick_device(args.device)
    print(f"[device] {device}")

    print(f"[load] model={args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).eval().to(device)

    if args.compile:
        try:
            model = torch.compile(model)  # type: ignore[attr-defined]
            print("[compile] enabled")
        except Exception as e:
            print(f"[compile] skipped: {e}")

    base = "In LLM inference, the first token often costs the most. Engineers call it TTFT."
    prompts: List[TrialConfig] = [
        TrialConfig("short_prompt", base, args.tokens),
        TrialConfig(
            "medium_prompt",
            base + " " + (" We profile to find bottlenecks." * 4),
            args.tokens,
        ),
        TrialConfig(
            "long_prompt",
            base + " " + (" Telemetry helps us tune the engine." * 12),
            args.tokens,
        ),
    ]

    os.makedirs(args.outdir, exist_ok=True)

    reports: List[TrialReport] = []
    for tr in prompts:
        rep = run_trial(
            model=model,
            tokenizer=tokenizer,
            device=device,
            trial=tr,
            base_trace_dir=args.outdir,
            include_cuda_activity=bool(args.cuda_activity),
        )
        reports.append(rep)

    print("\n================= MISSION SUMMARY =================")
    header = (
        f"{'tag':<14} {'prompt_len':>10} {'tokenize':>10} "
        f"{'TTFT(ms)':>10} {'steady(ms)':>12} {'actual_tok':>10} "
        f"{'ms/token':>10} {'tok/s':>8} {'peakRSS(MB)':>12}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.tag:<14} {r.prompt_len:>10} {r.tokenize_ms:>10.1f} "
            f"{r.ttft_ms:>10.1f} {r.steady_ms:>12.1f} {r.actual_tokens:>10d} "
            f"{r.ms_per_token:>10.2f} {r.tokens_per_sec:>8.1f} {r.peak_rss_mb:>12.1f}"
        )

    print("\nDone. Open TensorBoard:   tensorboard --logdir ./traces")
    print("PYTORCH_PROFILER → select short/medium/long and view Trace/Operator.")


if __name__ == "__main__":
    main()
