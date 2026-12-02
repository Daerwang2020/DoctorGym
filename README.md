# DoctorGym

**Beyond Complete-Chart Shortcuts: Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution**

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache--2.0-blue.svg)](LICENSE)
[![Paper: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.9–3.12](https://img.shields.io/badge/Python-3.9--3.12-3776AB.svg)](https://www.python.org/)
[![OpenEMR 8.5.0](https://img.shields.io/badge/EHR-OpenEMR%208.5.0-2b7a62.svg)](https://github.com/openemr/openemr)
[![HuggingFace Dataset](https://img.shields.io/badge/HuggingFace-DoctorGym-FFD21E.svg)](https://huggingface.co/datasets/user=Ziqianwwww/DoctorGym)

<p align="center">
  <img src="assets/fig1_architecture.png" alt="DoctorGym architecture and four-stage standing-order verification" width="88%">
</p>

> **Core Thesis:** In clinical practice, a physician's primary cognitive work is deciding *which tests to order and which evidence to acquire*—every diagnostic order encodes a clinical hypothesis. Existing medical benchmarks short-circuit this reasoning by handing models pre-assembled complete charts, implicitly leaking which variables matter. **DoctorGym** closes this gap with an executable clinical environment spanning **10 frozen tracks** (`19,297` instances; `4,888` source-distinct patient keys), **three synchronized EHR interfaces** (MCP tools, Semantic DOM, native OpenEMR 8.5.0), and an independent **four-stage SQLite order-ledger auditor** (*Acquire → Document → Commit → Ledger*).

---

## Quickstart (30 Seconds, Zero Credentials)

The core environment runs on the **Python standard library alone**—no PhysioNet credentials, Docker containers, or paid API keys are required to install and run the synthetic clinical workflow suite.

```bash
git clone https://github.com/Daerwang2020/DoctorGym.git
cd DoctorGym
pip install -e .

# 1. Verify synthetic ordering (3/3) + counterfactual Disclosed vs. Masked reassessment (2/2)
doctorgym verify

# 2. Watch a step-by-step clinical encounter walkthrough
doctorgym demo --case routine

# 3. Inspect the 10-track catalog and frozen benchmark leaderboard
doctorgym tracks
doctorgym leaderboard
```

### Gymnasium-Style Python API

```python
import doctorgym

with doctorgym.make("routine", max_steps=20) as env:
    obs, info = env.reset(seed=47)
    print(info["brief_en"])  # Order HGB in minutes 0-5, wait for posting, acknowledge & document

    obs, reward, done, trunc, info = env.step({"type": "order", "code": "HGB"})
    obs, reward, done, trunc, info = env.step({"type": "advance", "minutes": 15})
    order_id = obs["orders"][0]["order_id"]
    result = obs["orders"][0]["result"]
    env.step({"type": "acknowledge", "order_id": order_id})
    env.step({"type": "note", "text": f"{result['label']} {result['value']} {result['unit']}"})
    obs, reward, done, trunc, info = env.step({"type": "finish"})
    print("Verified success:", info["success"])
```

Run the full ready-to-use scripts in [`examples/`](examples/):
- [`examples/quickstart_python.py`](examples/quickstart_python.py) — minimal 30-line pure-Python episode loop
- [`examples/eval_openai_agent.py`](examples/eval_openai_agent.py) — evaluate **any** OpenAI / OpenRouter / vLLM / SGLang / Ollama model in 1 command (zero extra dependencies)
- [`examples/load_from_huggingface.py`](examples/load_from_huggingface.py) — load synthetic fixtures & frozen leaderboards via `datasets.load_dataset`

---

## Key Empirical Findings & Benchmark Leaderboard

<p align="center">
  <img src="assets/fig2_gap_and_eicu.png" alt="Complete-chart shortcut vs. autonomous inquiry and eICU cost-return frontier" width="96%">
</p>

1. **Complete-Chart Shortcut vs. Autonomous Inquiry (`N = 228` same MIMIC-IV patients):** Six frontier models saturate at **227–228/228 (99.6–100%)** when baseline and repeat labs are pre-supplied, yet drop to **107–203/228 (46.9–89.0%)** when deciding the initial test—and **92–100%** of frontier failures are premature `defer` decisions rather than ordering the wrong test.
2. **Uncalibrated Paid Inquiry (`N = 300` eICU stays):** Spending `1.35–4.75` paid queries/stay trails a zero-query prior (`p = 0.30`, net return `0.8060` vs. `0.5151–0.6705`), and all six frontier models suffer worse final-step Brier than episode-mean Brier.
3. **Unverified Order Mutation & Interface Friction (`N = 16` standing-order patients, 192 factorial sessions):** Two 27B checkpoints modify `8/16` orders each, yet only `1/8` vs. `4/8` mutations follow retrieving the newly posted lab report while `12/14` unretrieved runs cite stale values.
4. **Post-Training Decoupling (`Qwen3.5-4B`):** Multi-task SFT raises autonomous workup completion (`153 -> 162/228`) while degrading complete-chart grading (`162 -> 154/228`), with only **1 of 23** newly completed patients gaining both.

### Frozen 10-Track Leaderboard ([`results/model_results.csv`](results/model_results.csv))

| Track / Endpoint | N | GPT-6.1 Sol | Kimi K3 | DeepSeek V4.1 Flash | Claude Sonnet 5.5 | Gemini 3.5 Flash | GLM 5.3 Flash | Qwen3.5-4B Base | 4B SFT | 4B +GRPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pilot, both grades | 12 | **12** | **12** | **12** | **12** | **12** | **12** | 8 | 8 | 8 |
| Both grades correct (complete chart) | 228 | **228** | **228** | **228** | 227 | **228** | 227 | 162 | 154 | 152 |
| Autonomous workup completed | 228 | 146 | **203** | 118 | 159 | 107 | 156 | 153 | 162 | 161 |
| Native OpenEMR 8.5.0 completed | 10 | **9** | **9** | 5 | 6 | 3 | 2 | 0 | 0 | 0 |
| Native OpenEMR 8.5.0 partial score | 10 | **0.7381** | 0.5981 | 0.3794 | 0.4238 | 0.3725 | 0.3225 | 0.1000 | 0.1000 | 0.1000 |
| eICU active inquiry net return | 300 | 0.6361 | 0.5451 | **0.6705** | 0.5963 | 0.5481 | 0.5151 | 0.6901 | 0.6888 | 0.6898 |
| 24-hour ICU rounds score | 100 | 0.5099 | 0.4993 | **0.5323** | 0.4782 | 0.5115 | 0.4763 | 0.3458 | 0.3740 | 0.3564 |
| CXR, five-label macro F1 | 234 | 0.6940 | 0.6853 | 0.5886 | 0.6369 | **0.7123** | 0.6666 | 0.7289 | 0.7104 | 0.7058 |
| CXR, edema macro F1 | 234 | 0.7195 | 0.6698 | 0.6271 | 0.6989 | **0.7329** | 0.6831 | 0.6563 | 0.7077 | 0.7077 |
| Potassium trend macro F1 | 335 | 0.4045 | 0.1653 | 0.2827 | 0.3526 | **0.4555** | 0.2583 | 0.1752 | 0.1949 | 0.1968 |
| Recheck prediction AUROC | 2,303 | **0.5470** | 0.5329 | 0.5075 | 0.5362 | 0.5231 | 0.5278 | 0.5054 | 0.5073 | 0.5056 |

### Interface Failure Attribution (`MCP` vs. `Semantic DOM` vs. `Native OpenEMR`)

<p align="center">
  <img src="assets/fig3_interface_failures.png" alt="First-unmet-stage failure attribution and call budgets across interfaces" width="88%">
</p>

---

## How DoctorGym Compares

| Benchmark | Autonomous Inquiry | Real EHR | Multi-Interface | Causal Evidence Audit | Standing-Order Ledger | RL Post-Training |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MedAgentBench | — | FHIR | — | — | — | — |
| AgentClinic / SDBench | ✓ | — | — | — | — | — |
| MedCUA-Bench | — | ✓ | — | — | — | — |
| MedUIGym | — | — | ✓ | — | — | — |
| **DoctorGym (Ours)** | **✓** | **OpenEMR 8.5.0** | **MCP / DOM / Pixel** | **Disclosed vs. Masked** | **4-Stage SQLite** | **SFT + veRL GRPO** |

---

## Evaluate Your Own Model

### Option A — Any OpenAI-Compatible API (Fastest, Synthetic Ordering Suite)

```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.openai.com/v1"  # or http://127.0.0.1:8000/v1 for local vLLM/SGLang
python3 examples/eval_openai_agent.py --model gpt-4o-mini --cases routine missing repeat
```

### Option B — Paired Counterfactual Standing-Order Audit (`MCP` / `Semantic DOM` / `Native OpenEMR`)

Install the optional interface dependencies (`Python 3.12` recommended):

```bash
pip install -e '.[interfaces]'
python -m playwright install chromium

# Verify scripted MCP + Semantic DOM + Chronological replay (0 model calls)
doctorgym verify --interfaces

# Evaluate an OpenAI-compatible model across BOTH Disclosed & Masked arms + 4-stage SQLite audit
doctorgym eval \
  --endpoint http://127.0.0.1:8000 \
  --model "$MODEL_ID" --snapshot "$MODEL_REVISION" \
  --channel mcp --paired --out runs/my_model
```

Flags:
- `--channel semantic` — Semantic DOM browser adapter
- `--channel native --native-coordinates normalized_1000` — Native OpenEMR 8.5.0 pixel CUA
- `--form-v2` — enable inactive-field schema tolerance (§5.3)
- `--panel examples/clinical_review_demo_en.json` — English standing-order counterfactual fixture

### Option C — Live Native OpenEMR 8.5.0 (Docker Compose)

```bash
python3 -c 'import secrets, os; os.umask(0o077); f=open(".env","x"); print("OPENEMR_USER=clinician","OPENEMR_PORT=19741",*(k+"="+secrets.token_hex(20) for k in ("OPENEMR_PASSWORD","OPENEMR_DB_ROOT_PASSWORD","OPENEMR_DB_PASSWORD")),sep="\n",file=f); f.close()'
docker compose -p doctorgym-preview -f compose.yaml -f scripts/clinical_review_native.compose.yaml up -d --wait mysql openemr
docker compose -p doctorgym-preview -f compose.yaml -f scripts/clinical_review_native.compose.yaml run --rm --no-deps openemr-seed
set -a && source ./.env && set +a
export DG_NATIVE_OPENEMR_URL=http://127.0.0.1:19741
python scripts/verify_clinical_review_native.py --compose-project doctorgym-preview --seed examples/clinical_review_demo.json
doctorgym verify --interfaces --native
```

<p align="center">
  <img src="assets/openemr_preview.png" alt="Live synthetic OpenEMR 8.5.0 chart" width="76%">
</p>

---

## Data Governance & PhysioNet Compliance

DoctorGym **never redistributes restricted patient-level clinical records**. Everything in this repository and on HuggingFace is either 100% synthetic fixtures or verified aggregate statistics:

| Component | Included in GitHub / HF? | Access Route |
| :--- | :--- | :--- |
| Synthetic ordering & standing-order reassessment fixtures (`4` encounters) | Yes (`Apache-2.0`) | Immediate, credential-free |
| Frozen aggregate leaderboards & audit tables (`results/*.csv`) | Yes (`CC BY 4.0`) | Immediate, credential-free |
| OpenEMR 8.5.0 Compose, MCP/DOM/CUA harness, 4-stage auditor & veRL scripts | Yes (`Apache-2.0`) | Immediate |
| MIMIC-IV Demo 2.2 two-round OpenEMR replay (`10` held-out encounters) | Via download script | Open ([PhysioNet ODbL](https://physionet.org/content/mimic-iv-demo/2.2/)) |
| Full MIMIC-IV / eICU-CRD / CheXpert clinical cohorts | Construction scripts only | Credentialed ([MIMIC-IV](https://physionet.org/content/mimiciv/) · [eICU](https://physionet.org/content/eicu-crd/2.0/) · [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/)) |

Detailed cohort reconstruction, clinician-review web server, and veRL SFT/GRPO training instructions are documented in [`REPRODUCTION.md`](REPRODUCTION.md), [`BENCHMARK_CARD.md`](BENCHMARK_CARD.md), and [`CLINICAL_REVIEW_SCORING.md`](CLINICAL_REVIEW_SCORING.md).

---

## Repository Layout

```text
.
├── doctorgym/                # Public Python package (doctorgym.make) and `doctorgym` CLI
├── clinicalworld/            # Deterministic runtime, SQLite order ledger, synthetic cases & OpenEMR adapters
├── examples/                 # Ready-to-run quickstart, OpenAI-compatible agent eval, HF loader & demo panels
├── results/                  # All 20 frozen aggregate CSV/JSON tables from the paper
├── scripts/                  # 4-stage auditing, cohort builders, OpenEMR verification & veRL training
├── benchmark/                # 10-track task registry specification (tasks.json)
├── assets/                   # Publication figures & synthetic OpenEMR preview
├── tests/                    # Unit & workflow verification suite
├── BENCHMARK_CARD.md         # Benchmark specification and evaluation protocol
├── REPRODUCTION.md           # Authorized cohort reconstruction & SFT/GRPO guide
└── CITATION.cff              # Machine-readable citation metadata
```

---

## Citation

```bibtex
@misc{doctorgym2026,
  title  = {DoctorGym: Beyond Complete-Chart Shortcuts---Benchmarking Clinical Agents from Autonomous Diagnostic Inquiry to Verified Order Execution},
  author = {DoctorGym Authors},
  year   = {2026},
  note   = {Executable clinical benchmark and reinforcement learning environment}
}
```

## License

- **Project-owned code & synthetic fixtures:** [Apache-2.0](LICENSE)
- **Paper & aggregate benchmark tables:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Upstream software & clinical datasets:** OpenEMR, MariaDB, MIMIC-IV, eICU-CRD, CheXpert, OpenI, and AbdomenAtlas remain governed by their respective upstream terms (see [`NOTICE`](NOTICE)).
