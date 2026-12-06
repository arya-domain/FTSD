# Function-Space Temporal Self-Distillation

<div align="center">
  <p><strong><a href="https://aryan-das.netlify.app/">Aryan Das</a>*, <a href="https://iitk.ac.in/arnab-bhattacharya">Arnab Bhattacharya</a>, <a href="https://scholar.google.com/citations?user=7x6GZ1EAAAAJ&hl=en">Vinay Kumar Verma</a>*</strong></p>
  <p>Indian Institute of Technology Kanpur, India</p>
  <p><em>* Equal contribution</em></p>
</div>

<div align="center">
  <a href="https://arxiv.org/abs/2610.19687">
    <img src="https://img.shields.io/badge/arXiv-2610.19687-b31b1b.svg?style=for-the-badge" alt="arXiv Paper">
  </a>
</div>

<div align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB.svg?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.9-EE4C2C.svg?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/vLLM-0.12-30A2FF.svg?style=flat-square" alt="vLLM">
  <img src="https://img.shields.io/badge/DeepSpeed-ZeRO--1-0A66C2.svg?style=flat-square" alt="DeepSpeed">
  <img src="https://img.shields.io/badge/Task-RLVR_Self--Distillation-blue.svg?style=flat-square" alt="Task">
</div>


---

Official repository for **"Function-Space Temporal Self-Distillation"**.

---

## 📖 Abstract

<p align="justify">
Reinforcement Learning with Verifiable Rewards (RLVR) improves reasoning in language models, but scalar outcomes provide coarse supervision over response trajectories. Self-distillation offers denser token-level guidance by comparing an unassisted policy with a feedback-informed self-teacher, yet the teacher evolves with the student, creating unstable targets and motivating additional regularization. We introduce <strong>Function-Space Temporal Self-Distillation (FTSD)</strong>, a single-policy framework that combines current privileged adaptation with function-space temporal consolidation. FTSD stores sparse historical next-token distributions as fixed temporal targets, providing temporal separation without maintaining a persistent teacher model. It further introduces privileged disagreement correction to explicitly suppress locally overvalued actions, reliability-adaptive grounding that strengthens reference supervision when self-generated evidence repeatedly fails, and quality- and coverage-aware temporal memory that retains verified behaviors and improves privileged demonstrations. Across reasoning and tool-use benchmarks, FTSD achieves the highest average accuracy under a 5-hour training budget, improving over the strongest baseline by approximately 4% points on average while reducing peak memory from about 70 GB to 56 GB on Olmo3-7B-Instruct.
</p>

---

## 💡 Key Highlights

1. **Temporal knowledge without a teacher model**: Sparse historical next-token distributions serve as fixed temporal targets alongside current privileged adaptation, giving temporally separated supervision with a **single resident policy**.
2. **Privileged disagreement correction**: Suppresses candidates the unassisted policy strongly overvalues but the privileged view rejects, a directional correction beyond distribution matching.
3. **Reliability-adaptive grounding**: Reference supervision strengthens when the policy repeatedly fails on a problem and fades as reliable solutions emerge.
4. **Quality- and coverage-aware temporal memory**: Retains diverse, non-redundant verified behaviors and improves the privileged demonstrations.
5. **Higher accuracy, fewer tokens, less memory**: About **+4 points** average accuracy over the strongest baseline at 5h. On Olmo3-7B-Instruct it reaches the highest accuracy with the fewest generated tokens, and peak memory drops from **~70 GB to 56 GB** because no EMA teacher is kept.

<p align="center">
  <img src="assets/tokens_vs_acc.png" width="420"/>
</p>
<p align="center"><em>Average generated tokens vs. avg@16 accuracy (Olmo3-7B-Instruct, 5h, five tasks).</em></p>

---

## 🧠 Method

<p align="center">
  <img src="assets/method_overview.png" width="900"/>
</p>

<p align="justify">
For each query, the policy samples rollouts in <em>Agent</em> mode, and a verified successful rollout becomes a demonstration. The <em>Student</em> mode predicts from the query alone. The <em>Teacher</em> mode conditions on the query plus the demonstration and provides token-level supervision. Verified solutions are stored as sparse function-space targets in a cache and later replayed for temporal consolidation. This preserves useful past behavior without a separate parameter-space teacher.
</p>

**Objective**

$$
\mathcal{L}(\theta; s) = (1-\rho_s)\big(\mathcal{L}_{\text{cur}} + \lambda_{\text{neg}}\,\mathcal{L}_{\text{neg}}\big) + \rho_s\,\mathcal{L}_{\text{temp}} + \lambda_{\text{CE}}\,\mathcal{L}_{\text{CE}}
$$

| Term | Component | Description | Code |
| :--- | :--- | :--- | :--- |
| $\mathcal{L}_{\text{cur}}$ | Current privileged adaptation | Generalized JSD (α = 0.5) between student and demonstration-conditioned self-teacher on on-policy rollouts, over the student's top-100 tokens + tail. Demonstration source: verified sibling → cached verified trajectory → reference. | `compute_generalized_jsd` (`common.py`) |
| $\mathcal{L}_{\text{neg}}$ | Privileged disagreement correction | Hinge (margin γ = 0.5) on student top-K candidates the teacher rejects. | `privileged_neg_hinge` (`train.py`) |
| $\mathcal{L}_{\text{temp}}$ | Function-space temporal consolidation | Replay of cached top-32 teacher distributions as fixed targets. | `TemporalCache` (`train.py`) |
| $\mathcal{L}_{\text{CE}}$ | Reliability-adaptive grounding | Reference cross-entropy weighted per problem by $w_p=\mathrm{clip}((\tau-\hat r_p)/\tau,0,1)$. | `_w_ce` (`train.py`) |

$\rho_s$ cycles from 0.3 to 0.5 with period 5. The cache uses quality-and-coverage replacement and sampling (β = 0.5). It is seeded with 128 references, refreshed every 4 steps, and half of it is bulk-refreshed every 10 steps.

---

## 📈 Main Results

Highest avg@16 within 1-hour and 5-hour training budgets on 4× NVIDIA GH200. Baseline numbers are from SDPO (Hübotter et al., 2026).

<p align="center">
  <img src="assets/table1_results.png" width="900"/>
</p>

### Memory Footprint

<p align="center">
  <img src="assets/peak_memory.png" width="900"/>
</p>
<p align="center"><em>(a) Peak memory on Olmo3-7B-Instruct: FTSD needs no extra model copy. (b) The gap grows with model size.</em></p>

---

## 📁 Repository Structure

```
FTSD/
├── train.py              # Trainer: rollouts, the four loss terms, TemporalCache,
│                         #   balanced sampler, bulk refresh, checkpointing, evaluation
├── common.py             # Prompt formatting, SDPO verifiers, generalized JSD
├── val.py                # vLLM avg@n validator (also usable standalone)
├── ds_zero1.json         # DeepSpeed ZeRO-1, optimizer states offloaded to CPU
├── run.sh                # Launcher: hardware profile, model × task loop, training budget
├── env_preparation.sh    # Builds .venv, links libcurand, downloads models/
├── requirements.txt      # Pinned Python packages
├── data/                 # {tooluse,chemistry,biology,physics,material}_{train,test}.json
├── assets/               # Figures used in this README
├── models/               # Model weights            (created by env_preparation.sh)
├── .venv/                # Python environment       (created by env_preparation.sh)
└── results/              # One folder per model/task (created by run.sh)
```

---

## 🛠️ Models & Benchmarks

### Base Models
*   **Qwen3-8B**: [HuggingFace Hub](https://huggingface.co/Qwen/Qwen3-8B)
*   **Olmo-3-7B-Instruct**: [HuggingFace Hub](https://huggingface.co/allenai/Olmo-3-7B-Instruct)

### Benchmarks (SDPO splits)

| Task | Source | Train | Test |
| :--- | :--- | :---: | :---: |
| Chemistry | SciKnowEval | 1,890 | 210 |
| Physics | SciKnowEval | 720 | 80 |
| Biology | SciKnowEval | 450 | 50 |
| Materials | SciKnowEval | 841 | 94 |
| Tool use | ToolAlpaca | 4,046 | 68 |

---

## 🚀 Getting Started

### 📋 Environment

One script prepares everything inside the repository: a Python 3.12 virtual environment (`.venv/`), the libcurand link DeepSpeed needs, and both models at the revisions used in the paper (`models/`, ~32 GB).

```bash
bash env_preparation.sh
```

| Option | Effect |
| :--- | :--- |
| `SKIP_MODELS=1` | Build the environment only |
| `INSTALL_FLASH_ATTN=1` | Also install flash-attn 2.8.3 (otherwise PyTorch SDPA is used) |

### 🏋️ Training

```bash
HW=gh200x4 bash run.sh                             # 2 models × 5 tasks, 5 h each
MODELS=olmo3 TASKS=tooluse HOURS=1 bash run.sh     # one combination, 1 h
```

`MODELS`: `qwen3`, `olmo3`. `TASKS`: `tooluse`, `chemistry`, `biology`, `physics`, `material`. `HOURS` limits **accumulated optimization time**, which excludes start-up, validation and checkpointing. Results go to `results/<model>/<task>/`.

### 🖥️ Hardware Profiles

The global batch is identical in every profile: **32 problems × 8 rollouts per step**. Losses are normalized by the global token count, so the update does not depend on the number of GPUs.

| `HW` | GPUs | Problems per GPU |
| :--- | :--- | :---: |
| `gh200x4` (default, paper) | 4× GH200 | 8 |
| `h200x4` | 4× H200 | 8 |
| `h100x8` | 8× H100 80 GB | 4 |

Use `GPUS=4,5,6,7` to choose physical devices. On H100, lower `EVAL_GPU_MEM` or `LOSS_MICRO_BATCH` if memory runs out.

### ⚙️ Training Configuration

| Setting | Value | Setting | Value |
| :--- | :--- | :--- | :--- |
| Problems × rollouts / step | 32 × 8 | Optimizer | AdamW, lr 1e-5, wd 0.01, clip 1.0 |
| Max response / prompt tokens | 8192 / 2048 | LR schedule | warmup 10, cosine to 1e-6 over 200 steps |
| K_cur (top-K + tail) | 100 | Precision | bf16 compute, fp32 master weights |
| JSD α | 0.5 | K_temp | 32 |
| γ / λ_neg | 0.5 / 0.1 | τ_succ, refresh H | 0.5, 4 |
| λ_CE, τ, EMA ν | 0.1, 0.6, 0.3 | Bulk refresh F / fraction | 10 / 0.5 |
| ρ cycle | 0.3 → 0.5, period 5 | Coverage β, seed | 0.5, 128 |
| Validation | avg@16, T = 0.6, top-p 0.95, every step | | |

---

## 🙏 Acknowledgements

The benchmarks, verifiers and evaluation protocol follow [SDPO](https://arxiv.org/abs/2601.20802) (Hübotter et al., 2026).

---

## ✏️ Citation

If you find this work or codebase useful for your research, please cite our paper:

```bibtex
@article{das2026ftsd,
  title   = {Function-Space Temporal Self-Distillation},
  author  = {Das, Aryan and Bhattacharya, Arnab and Verma, Vinay Kumar},
  journal = {arXiv preprint arXiv:2610.19687},
  year    = {2026}
}
```
