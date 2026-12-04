# 🐍 PyRootTrace: A Tutor That Finds the Root Cause of Your Python Bugs

> **Don't show the fix. Trace the bug, name the misconception, and prove the next practice problem actually catches it.**

![tests](https://img.shields.io/badge/tests-12%20passing-brightgreen) ![python](https://img.shields.io/badge/python-3.11%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

**Developer:** Naman, Indian Institute of Technology, Delhi

**2-Minute Demo Video:** [WATCH HERE](https://youtu.be/Jz2t29e5fIk)

![X-Ray panel](docs/xray.png)

## 🌟 Highlights

- **What it does:** A student submits a buggy Python function. PyRootTrace runs it, traces how it actually executed, identifies which of 5 common misconceptions caused the bug, and gives a Socratic hint with no code spoilers.
- **What is new:** (1) diagnosis grounded in a real execution trace plus AST analysis, not just static text; (2) a dual-solver sandbox gate that checks every generated practice problem against a correct solution and a simulated buggy one; (3) cross-session tracking of whether the misconception persists.
- **Try it with no API key and no GPU:** the app falls back to deterministic AST diagnosis and pre-verified practice problems when no LLM is running (see Quick Start).

## Contents

[Quick Start](#quick-start-no-api-key-needed) | [Why](#why-i-built-this) | [What is different](#what-makes-this-different-from-a-plain-llm-wrapper) | [Architecture](#system-architecture) | [Misconceptions](#the-5-python-misconceptions-tracked) | [Demo](#60-second-demo-walkthrough) | [Results](#results) | [Limitations](#limitations-and-honest-notes) | [Future work](#future-work) | [Layout](#project-layout) | [License](#license-and-contact)

---

## 🚀 Quick Start (no API key needed)

```bash
git clone https://github.com/namanjangra1/pyroottrace.git && cd pyroottrace
python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt && cp .env.example .env && uvicorn backend.main:app --port 8000
```

Open **http://127.0.0.1:8000** for the web IDE and Judge X-Ray panel, or **http://127.0.0.1:8000/docs** for the API.

**Enable the live LLM** (better hints and live problem generation):

```bash
ollama pull qwen2.5-coder:7b
ollama serve
```

Without Ollama the app still works: it uses deterministic AST diagnosis and the sandbox-verified cached problems in `data/verified_cache.json`.

**Run the tests and the benchmark:**

```bash
python -m pytest -q                              
python3 -m eval.eval_benchmark                   
python3 -m eval.eval_benchmark --live-llm       
```

**Docker:**

```bash
docker build -t pyroottrace .
docker run -p 8000:8000 --env-file .env pyroottrace
```

To let the container reach Ollama on your host, set `OPENAI_BASE_URL=http://host.docker.internal:11434/v1` in `.env`. On Linux, also add `--add-host=host.docker.internal:host-gateway` to `docker run`.

---

## 💡 Why I Built This

Students often write code they believe is logically sound, hit a failing test, and still have no idea *why* their mental model broke. Showing the correct answer encourages copying the fix without correcting the habit, so the same class of bug shows up on the next problem.

A wrong output rarely explains the cause. Returning `None`, getting `[4, 5]` instead of `[5]`, or missing the last value in a loop are symptoms of specific, recurring Python misconceptions. PyRootTrace traces how the code actually executed, identifies the likely root misconception without leaking the solution, tracks whether it persists across sessions, and serves verified follow-up problems designed to catch the same mistake if the student repeats it.

---

## 🔀 What Makes This Different From a Plain LLM Wrapper

Pasting buggy code into an LLM and asking it to guess the mistake and write a follow-up question breaks in two predictable ways:

1. **Observational equivalence.** Different bugs can produce the same wrong output. Reading static text misses how variables and loops behaved before the failure.
2. **Unreliable problem generation.** In our live benchmark, a local 7B model produced a parseable, gate-passing trap problem on its first attempt in only **1 of 5 runs**. Unchecked, students would get broken test cases or questions they can pass without fixing their misconception.

PyRootTrace addresses both:

- **Execution-grounded diagnosis.** Before the LLM is called, a restricted subprocess extracts AST red flags and records line-by-line local variable state (`sys.settrace`) on the failing input.
- **Counterfactual dual-solver gate.** Every generated problem must include a `canonical_solution` and a `buggy_simulation` that encodes the target misconception. Both run in the sandbox. A candidate is rejected unless the canonical solution passes every test **and** the buggy simulation parses cleanly and fails at least one trap test. If live retries are exhausted, the system serves a problem from a pre-verified cache.

The gate verifies a problem against a *simulated* version of the misconception. It does not guarantee the problem catches every way a real student might err.

---

## 🏗️ System Architecture

```text
Student submits buggy Python function
                |
                v
+----------------------------------------------------------+
| 1. AST + Execution Tracer (backend/tracer.py)            |
|    - Static `ast` pass flags M1-M5 structural patterns   |
|    - Separate `python -I` subprocess (2s / 2,000 steps)  |
|    - `sys.settrace` records line-by-line local state     |
|    - Deep-copies inputs, captures stdout, strict `==`    |
+---------------------------+------------------------------+
                            | AST signals + runtime trace
                            v
+----------------------------------------------------------+
| 2. Hybrid Classifier (backend/classifier.py)             |
|    - Qwen2.5-Coder-7B-Instruct (structured JSON output)  |
|    - Fuses LLM scores with deterministic AST priors,     |
|      renormalized to sum to 1.0                          |
|    - Regex anti-spoiler filter blocks code in hints      |
|    - Falls back to AST-only rules if LLM is offline      |
+---------------------------+------------------------------+
                            | P(M1..M5)
                            v
+----------------------------------------------------------+
| 3. Cross-Session M-BKT Tracker (backend/mbkt.py, SQLite) |
|    - Persists bug belief P(B_m) in [0.02, 0.98] per user |
|    - Soft Bayesian update on errors; decay on trap pass  |
|    - Needs consecutive passes to reach <= 0.15           |
+---------------------------+------------------------------+
                            | Active misconception M_k
                            v
+----------------------------------------------------------+
| 4. Counterfactual Trap Generator (backend/generator.py)  |
|    - New problem + canonical + buggy simulation          |
|    - Dual-solver sandbox gate with rejection + retry     |
|    - Pre-verified cache fallback (verified_cache.json)   |
+----------------------------------------------------------+
```

---

## 🐛 The 5 Python Misconceptions Tracked

| ID | Misconception | Typical bug pattern |
| :--- | :--- | :--- |
| `M1_PREMATURE_RETURN` | Premature loop return | `return` inside an `if/else` on iteration 0, or exiting early before checking all elements |
| `M2_MUTATION_ALIASING` | In-place mutation and aliasing | `.remove()` / `.pop()` on a list while iterating over it, or assuming `b = a` makes a copy |
| `M3_BOUNDARY_OFF_BY_ONE` | `range()` and slice exclusivity | Treating the stop value in `range(a, b)` or `arr[a:b]` as inclusive |
| `M4_INPLACE_NONETYPE` | In-place methods return `None` | `out = arr.sort()`, `arr.reverse()`, or `print()` instead of `return` |
| `M5_ACCUMULATOR_RESET` | Accumulator scope reset | `total = 0` or `res = []` placed inside the loop body |

---

## 🎬 60-Second Demo Walkthrough

1. Open `http://127.0.0.1:8000` and select `[seed_01] Contains Target Number`.
2. Paste this premature-return bug and click **Run & Diagnose**:
   ```python
   def has_target(nums, target):
       for n in nums:
           if n == target:
               return True
           else:
               return False
   ```
3. In the **Judge X-Ray** panel, watch:
   - `P(M1_PREMATURE_RETURN)` rise into the active zone.
   - The trace table showing the function returning `False` on the first element, before the rest of the list is checked.
   - A conceptual tracing question with no code spoilers.
   - **Inspect Hidden Canonical vs. Buggy Simulation**, which shows the gate check behind the next practice problem.
4. Click **Load Targeted Follow-Up Trap** and solve two traps correctly. `P(M1)` falls below the 0.15 line and the misconception is marked **REMEDIATED**.

---

## 📈 Results

All numbers were produced locally on Apple Silicon (macOS, Python 3.14) with `qwen2.5-coder:7b` through Ollama. Raw outputs are committed in `eval/` (`pytest_output.txt`, `results_deterministic.txt`, `results_live.txt`).

### Automated tests: 12 passed

- **Tracer and AST** (`test_tracer.py`): M1, M2, M4, M5 detection, `print()` capture, strict equality (`1 != True`), infinite-loop termination.
- **Classifier** (`test_classifier.py`): anti-spoiler blocking, M1 diagnosis (confidence 0.918), M3 diagnosis (confidence 0.836).
- **Generator gate** (`test_generator.py`): all 5 cached traps pass the dual-solver and AST checks; the gate rejects a weak problem whose buggy simulation passes every test.
- **End-to-end M-BKT** (`test_api.py`): SQLite persistence and the full remediation path:
  - Fail `seed_01` with M1: `P(M1)` 0.30 to 0.670, a verified trap is served
  - Pass trap 1: 0.670 to 0.187 (still above 0.15, needs confirmation)
  - Pass trap 2: 0.187 to 0.027 (at or below 0.15, **REMEDIATED**)

### Evaluation harness

| Track | Metric | Result |
| :--- | :--- | :--- |
| Diagnosis, AST + trace only (10 labeled cases) | Top-1 / Macro-F1 | 90.0% (9/10) / 0.933 |
| Diagnosis, AST + trace + Qwen2.5-Coder (same 10 cases) | Top-1 / Macro-F1 | 90.0% (9/10) / 0.933 |
| Generation, live model (1 run per class, 2 attempts each) | First-pass gate pass rate | 0% (0/5). Every live attempt was rejected by the parser/sandbox gate |
| Generation, served to the student | Problems passing the gate | 5/5, with the live model failing retries, so served problems came from the pre-verified cache |

**How to read this:**

- On this small set the deterministic AST rules already match the LLM-fused accuracy. The LLM's contribution here is the Socratic hint and problem generation, not a top-1 gain. N=10 is small (a 9/10 score has a 95% Wilson interval of roughly 60% to 98%), so treat it as a sanity check, not a benchmark.
- The 5/5 served rate is a guarantee of the gate plus the fallback cache, not a measurement of the live model. The measured live result is the 1/5 first-pass rate.

### Simulated error-free transfer (N = 200 simulated students)

| Condition | Assumed trap discriminability (CDR) | Error-free transfer |
| :--- | :---: | :---: |
| Baseline A: topic-random problem | 0.35 (assumed) | 43.3% |
| Baseline B: unverified LLM problem | 0.60 (assumed) | 61.5% |
| PyRootTrace: gate-verified problem | 1.00 (by construction) | 75.7% |

This is a **Monte-Carlo simulation of students, not a human study**. The CDR inputs for A and B are modeling assumptions, and PyRootTrace's 1.00 follows from the gate. It shows the expected benefit if verified problems do isolate the misconception, and it needs to be validated with real learners.

---

## ⚠️ Limitations 

- **Sandbox is not a security boundary.** `python -I` with a time limit and a step cap prevents runaway loops and keeps traces clean, but it does not isolate a hostile user. Run only trusted code locally. A public deployment needs container isolation (non-root user, memory and CPU limits, no network for the execution step).
- **Live generation with a 7B model is not yet reliable.** First-pass gate pass rate is 1/5, so the cache carries most served problems.
- **Small eval set.** The classification benchmark has 10 labeled programs, and there is no real student data yet.
- **Simulated transfer results.** See above.
- **Narrow scope.** Five misconceptions and short single-function problems.
- **Simulated bugs may differ from real ones.** The gate checks against a generated buggy solution, which may not match how real students err.
- **Probabilities are normalized, not calibrated.** They sum to 1.0, but calibration was not measured.
- **Persistence.** SQLite state resets on hosts with ephemeral disks.

## 🔮 Future Work

- Mutation-based buggy solutions and search-based trap inputs to raise live gate pass rate, plus retry prompts that include the gate's rejection reason.
- QLoRA fine-tuning on curated RunBugRun and CSEDM CodeWorkout subsets (not implemented in this submission).
- A larger evaluation set with real student bugs, a confusion matrix, and a static-LLM-only ablation.
- PostgreSQL for the state store and containerized execution for multi-user hosting.
- A classroom study to validate the simulated error-decay results.

---

## 📁 Project Layout

```text
pyroottrace/
├── backend/
|   ├── __init__.py
│   ├── schemas.py        
│   ├── tracer.py         
│   ├── classifier.py     
│   ├── generator.py      
│   ├── mbkt.py           
│   └── main.py           
├── data/
│   ├── seed_problems.json
│   └── verified_cache.json
├── frontend/
│   └── index.html        
├── eval/
│   └── eval_benchmark.py 
├── tests/
|   ├── test_api.py    
│   ├── test_classifier.py      
│   ├── test_generator.py           
│   └── test_tracer.py                 
├── docs/xray.png         
├── Dockerfile
├── .gitignore
├── requirements.txt
├── LICENSE
├── README.md
└── .env.example
```

---

## 📜 License and Contact

- **License:** MIT. `Qwen2.5-Coder-7B-Instruct` is released under Apache 2.0.
- **Developer:** Naman, Indian Institute of Technology, Delhi
- **Email:** namanjangra2020@gmail.com
- **AI assistance:** AI tools were used during development. All reported results come from running the code in this repository.
