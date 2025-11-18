# 🚀 LLM Profiler Mission — Engine Telemetry for PyTorch Models

> "Every LLM is a rocket engine.  
> Without telemetry, you don't know where the thrust goes."  
> — Engineer-Astronaut, Mission Log №4

This project is a **standalone telemetry bench** for PyTorch-based LLM inference.  
It profiles how your model spends time and memory across key flight phases:

- 🧩 **Tokenize** — preparing the input (fuel loading)
- 🚀 **Prefill / TTFT** — first token latency (engine ignition)
- 🛰️ **Decode / Steady-state** — multi-token generation (stable thrust)

The telemetry is collected via [`torch.profiler`](https://pytorch.org/docs/stable/profiler.html) and exported in **TensorBoard** format.

---

## 🌌 Mission Objectives

This experiment answers the most important production-level questions:

- How long does tokenization actually take?
- How expensive is TTFT compared to steady-state generation?
- How does prompt length affect latency and memory?
- Where exactly does the engine burn its fuel? (operator-level breakdown)
- What changes if you enable `torch.compile`, switch device, or change model?

**This is not a benchmark.**  
**This is an engineering flight recorder for your LLM engine.**

---

## ⚙️ Setup

### 1. Create environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### Supported devices

- 🧠 **CPU**
- 🍎 **MPS (Apple Silicon)** — timeline is CPU-only (PyTorch limitation)
- 💪 **CUDA (optional)** — full kernel traces available

---

## 🛠️ How It Works

The script runs **three trials**:

- `short_prompt`
- `medium_prompt`
- `long_prompt`

Each trial consists of:

### Tokenization phase
- Measured with a wallclock timer
- Also wrapped in `record_function("tokenize")`
- Shown in Trace view

### Prefill / TTFT
- Single-token `generate(max_new_tokens=1)`
- Measures "engine ignition" latency

### Decode / Steady-state
- `generate(max_new_tokens=N)`
- An end-to-end measurement of multi-token generation
- Used to approximate per-token throughput

### Operator breakdown
- Tables with the most expensive ATen ops

### Memory usage (RSS)
- Measured before/after the run
- Shows correlation with prompt length

All telemetry is saved in separate TensorBoard directories:

```
./traces/short_prompt/
./traces/medium_prompt/
./traces/long_prompt/
```

---

## 🚀 Launch the Mission

### Run the profiler

```bash
python profiler/mission_profiler.py --model gpt2 --tokens 32
```

### Inspect telemetry in TensorBoard

```bash
tensorboard --logdir ./traces
```

Then open:

- **PYTORCH_PROFILER → Trace** — see `tokenize`, `prefill::ttft`, `decode::steady`
- **PYTORCH_PROFILER → Operator** — find top operations
- **Overview** — high-level step summary (CPU Exec, Other, timing)

*(Note: On MPS, all execution is shown as CPU Exec — kernel-level MPS events are not exported.)*

---

## 🧠 Command Line Options

| Option            | Description                                        | Default    |
| ----------------- | -------------------------------------------------- | ---------- |
| `--model`         | HuggingFace model name                             | `gpt2`     |
| `--device`        | `auto` / `cpu` / `mps` / `cuda`                    | `auto`     |
| `--tokens`        | Number of new tokens for steady-state run          | `32`       |
| `--compile`       | Try `torch.compile` optimization (1/0)             | `0`        |
| `--cuda_activity` | Include CUDA trace events (1/0)                    | `0`        |
| `--outdir`        | Directory for profiler traces                      | `./traces` |

### Example: Profiling Different Models

```bash
# Small model for quick testing
python profiler/mission_profiler.py --model sshleifer/tiny-gpt2 --tokens 16

# Larger model with more tokens
python profiler/mission_profiler.py --model gpt2 --tokens 64 --device mps

# With torch.compile optimization
python profiler/mission_profiler.py --model gpt2 --tokens 32 --compile 1

# CUDA profiling (if GPU available)
python profiler/mission_profiler.py --model gpt2 --tokens 32 --device cuda --cuda_activity 1
```

---

## 📊 Output Example

After running all three prompts you will see something like:

```
================= MISSION SUMMARY =================
tag            prompt_len   tokenize   TTFT(ms)   steady(ms) actual_tok   ms/token    tok/s  peakRSS(MB)
--------------------------------------------------------------------------------------------------------
short_prompt           19        9.1      415.4       1256.8         32      39.27     25.5        376.0
medium_prompt          56        0.6       77.6        985.8         32      30.81     32.5        376.0
long_prompt           116        0.5       85.7        860.0         32      26.87     37.2        340.5
```

### Interpretation

- **Tokenization** — tiny numbers; noise dominates at this scale
- **TTFT** — varies across runs (single-run latency is unstable; real tests require averaging)
- **Steady-state** — consistent per-token timing (varies by model and device)
- **Memory** — grows with prompt length (as expected)

---

## 📁 Project Structure

```
my_articles/
├── profiler/
│   └── mission_profiler.py    # Main profiling script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## 🔍 Notes & Caveats

- **Tokenize** is measured both via wallclock timing and as a `record_function` region, but TensorBoard Overview shows only step-level stats.

- **Steady-state** here means end-to-end generation, not pure per-token decode. For pure decode timing, use manual `forward(use_cache=True)` loops.

- **MPS** does not expose GPU kernels to TensorBoard — this is expected.

- **LLM inference** has natural jitter; single-run TTFT is not stable.

- **Actual tokens** may differ from requested if EOS token is generated early.

---

## 🐛 Troubleshooting

**TensorBoard shows only one step**  
→ This is expected: the entire trial is a single profiled session.

**No GPU kernels shown on Mac**  
→ MPS does not export kernel traces.

**OOM on GPU**  
→ Reduce `--tokens` or switch to a smaller model.

**Tokenization looks "too fast"**  
→ At <2ms, measurement noise dominates; aggregate over many texts for meaningful tokenizer benchmarking.

**Model download fails**  
→ Check internet connection and HuggingFace access.

**CUDA not available**  
→ Use `--device cpu` or `--device mps` (Apple Silicon).

---

## 🛠️ Requirements

- Python 3.11+
- PyTorch 2.3+
- Transformers 4.44+
- TensorBoard 2.16+
- psutil 5.9+

---

## 📄 License

MIT
