<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img alt="LLM Energy Attribution" src="assets/logo-light.png" width=70%>
  </picture>
</p>

<p align="left">
    📝&nbsp;<a href="https://arxiv.org/abs/2608.00026">Paper</a>
    | 📊&nbsp;<a href="#results">Results</a>
    | 🚀&nbsp;<a href="#quick-start">Quick Start</a>
    | 📎&nbsp;<a href="#citation">Citation</a>
</p>

JouleShare: Request-Level Energy Attribution for Batched LLM Serving

AAAI 2027, Main Technical Track

## About
* **Fairness target.** The Shapley value splits shared cost by each request's average marginal contribution. It is the fair split of the energy of a batch.
* **Measured Shapley reference.** JouleShare replays every subset of a request group on vLLM, samples GPU power through NVML every 100 ms, integrates active GPU energy, and computes exact Shapley energy for every request. It does so under static batching and under continuous batching. Permutation sampling extends the reference to groups of 16 requests.
* **JCalib.** A ridge model over token-count features, trained on the measured Shapley shares, predicts each request's share online at about 0.003 ms per request. Its charges always sum to the measured energy.

## Framework

<p align="center">
<img src="assets/overview.png" alt="JouleShare overview" width="95%">
</p>

The offline harness builds request groups, replays every subset on vLLM, and integrates GPU power above the idle power. Exact Shapley values computed from these measurements audit the simple rules and supervise JCalib, which attributes energy at serving time.

## Results

Normalized L1 distance to the Shapley reference (lower is better). Token and Solo are token-proportional and standalone-proportional attribution. The first table covers the 16 model/workload runs on an NVIDIA A800, averaged over five groups of 8 requests per row. Prefill and Decode are the mean prompt and output tokens per request.

<p align="center">
<img src="assets/table_main_errors.png" alt="Token and Solo L1 per model and workload under static and continuous batching" width="85%">
</p>

The second table compares exact Shapley on groups of 8 with sampled Shapley on groups of 16, on an NVIDIA H100 with Qwen2.5-7B.

<p align="center">
<img src="assets/table_sampled_n16.png" alt="Token, Solo and JCalib L1 against exact and sampled Shapley on the H100" width="50%">
</p>

* Serving eight requests together uses 77% (static batching) and 69% (continuous batching) less energy than serving them one at a time.
* On average, token attribution charges 22% (static batching) and 23% (continuous batching) of a batch's energy to the wrong requests.
* The token gap reproduces on A800, A40 and H100 GPUs and on models from 1.5B to 14B parameters.
* JCalib lowers the mean error to 0.116 (static batching) and 0.177 (continuous batching) on the A800 and has the lowest error in every row of the second table. It beats even standalone-proportional attribution, which needs isolated runs of every request and cannot be used online.

<p align="center">
<img src="assets/online_accuracy.png" alt="Error per workload" width="48%">
<img src="assets/group_size_sweep.png" alt="Error versus group size" width="48%">
</p>

## Quick Start

**Setup.**

The paper used vLLM 0.8.2, PyTorch 2.6.0 and Transformers 4.51.3 with CUDA 12.4, one GPU per run (NVIDIA A800 80GB, A40 48GB and H100 80GB). The `gpu` extra installs these versions.
```bash
git clone https://github.com/rocky-lq/LLM-Energy-Attribution.git
cd LLM-Energy-Attribution
conda create -n jouleshare python=3.12 -y
conda activate jouleshare
pip install -e ".[gpu]"
```
Attribution and JCalib use only the Python standard library, so `pip install -e .` is enough to apply a trained model.

**1. Workloads.**

`data/` holds the four workloads of the paper. Each has 80 prompts, five groups of 8 requests for exact Shapley and two groups of 16 for sampled Shapley. Chat prompts are the first user turn of [ShareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/main/ShareGPT_V3_unfiltered_cleaned_split.json) conversations, LongBench prompts come from [LongBench](https://huggingface.co/datasets/zai-org/LongBench), and reasoning prompts are [GSM8K](https://github.com/openai/grade-school-math) questions. `data/README.md` describes the files and lists the licenses of the sources.

To build new groups from the full datasets, download them and run the builder.
```bash
python -m jouleshare.workloads.download
python -m jouleshare.workloads.build --output-root data/custom
```

**2. Measure the energy of every subset (GPU).**

Measure the idle power before any engine is loaded, then replay all 255 subsets of each 8-request group.
```bash
# idle power of the GPU, before loading the model
python -m jouleshare.measurement.idle --gpu-id 0 --output runs/demo/idle_gpu0.json

# static batching: every subset served as one batch, greedy decoding, up to 512 output tokens
python -m jouleshare.measurement.exact --regime static --model-path Qwen/Qwen2.5-7B-Instruct \
    --prompts-path data/chat_prompts.jsonl --groups-path data/n8/chat_groups.json \
    --idle-power-json runs/demo/idle_gpu0.json --output-dir runs/demo/static/qwen25_7b_chat --resume

# continuous batching: every subset replayed on one engine, requests arriving 0.5 s apart
python -m jouleshare.measurement.exact --regime continuous --model-path Qwen/Qwen2.5-7B-Instruct \
    --prompts-path data/chat_prompts.jsonl --groups-path data/n8/chat_groups.json \
    --idle-power-json runs/demo/idle_gpu0.json --output-dir runs/demo/continuous/qwen25_7b_chat --resume
```
Prefix caching is disabled in all measurements. The paper measured Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3, plus Qwen2.5-1.5B-Instruct as a smaller-scale check.

**3. Attribute.**

Compute the exact Shapley, Token and standalone charge of every request. The batching regime is recognized from the run directory.
```bash
python -m jouleshare.core.shapley --run-dir runs/demo/static/qwen25_7b_chat
python -m jouleshare.core.shapley --run-dir runs/demo/continuous/qwen25_7b_chat
```
Then fit and evaluate JCalib. It reports leave-one-group-out errors against Token and standalone attribution and saves the model fitted on all groups to `<run-dir>/jcalib/model.json`. Several run directories passed together are pooled into one calibration.
```bash
python -m jouleshare.core.jcalib --run-dir runs/demo/static/qwen25_7b_chat
```

**Apply JCalib.** `models/` holds the two calibrations used in the paper, one per batching regime. Each was fitted on Qwen2.5-7B-Instruct on an NVIDIA A800 over all four workloads (20 groups of 8 requests). A trained model splits the measured energy of a batch or accounting window from token counts alone.
```python
from jouleshare.core.jcalib import attribute, load_model

model = load_model("models/jcalib_static.json")
requests = [{"input_tokens": 812, "output_tokens": 240}, {"input_tokens": 95, "output_tokens": 512}]
charges = attribute(model, requests, batch_energy_j=1830.0)  # joules per request, summing to 1830.0
```

**4. Larger groups with sampled Shapley.**

Measure every prefix coalition of the 16-request groups along 200 antithetic permutations, then estimate Shapley. The estimate comes with bootstrap confidence intervals and the sampling noise floor, and JCalib is applied with the model in `models/` of the same regime, fitted on groups of 8.
```bash
python -m jouleshare.measurement.sampled --regime static --model-path Qwen/Qwen2.5-7B-Instruct \
    --prompts-path data/chat_prompts.jsonl --groups-path data/n16/chat_groups.json \
    --idle-power-json runs/demo/idle_gpu0.json --output-dir runs/demo_n16/static/chat
python -m jouleshare.core.sampled_shapley --run-dir runs/demo_n16/static/chat
```
Use `--regime continuous` for continuous batching. Every command prints all its options with `--help`.

## Reproducing the Paper

`analysis/` turns attributed run directories into the main results of the paper: the error table with bootstrap confidence intervals and paired permutation tests, the energy saved by batching, the error across group sizes, and the two figures above. Run steps 2 and 3 for every model and workload, then
```bash
pip install -e ".[analysis]"   # matplotlib, for the figures
python analysis/main_results.py --static runs/demo/static/* --continuous runs/demo/continuous/*
python analysis/group_size.py --static runs/demo/static/* --continuous runs/demo/continuous/*
python analysis/figures.py
```
Results are written to `results/` and figures to `figures/`.

## License
The code is released under the MIT License. The prompts in `data/` come from public datasets and keep their own licenses, listed in `data/README.md`.

## Citation
```bibtex
@inproceedings{luo2027jouleshare,
  title={JouleShare: Request-Level Energy Attribution for Batched LLM Serving},
  author={Luo, Qi and Li, Kunlin and Wang, Ziwen and Wang, Dongsheng and Chen, Yun},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```
