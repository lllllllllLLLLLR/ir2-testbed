# Search-R1 Testbed Submission and Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Search-R1+BM25 ranking submission and a localhost six-system comparison demo over the three `ir2-testbed` datasets.

**Architecture:** `pairs/13-search-r1/search_r1.py` owns the official prompt/action loop, a reusable BM25 retriever, deterministic RRF, and generation backends. `method.py` provides resumable batch ranking while `demo.py` and `web/` provide live and fixture HTTP presentation; both call the same core API.

**Tech Stack:** Python 3.10+, PyTorch/Transformers for the locked checkpoint, existing rank-bm25/nltk/sentence-transformers/pytrec-eval dependencies, Python standard-library HTTP server, vanilla HTML/CSS/JavaScript, unittest/pytest-compatible tests.

**Spec:** `docs/superpowers/specs/2026-11-28-search-r1-testbed-demo-design.md`

## Global Constraints

- Pair path is `pairs/13-search-r1`; do not modify the shared `testbed.py` scoring contract.
- Model is `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2` revision `1f8407f4b3723c8934e6ef4df0d9dea5391b9d59`.
- Default action budget is 4, observation depth is 3, retrieval/fusion depth is 101, and RRF constant is 60.
- Search-R1 uses BM25 for the original query and generated subqueries; BM25 is the closest baseline.
- The shared core receives question text and retriever only; qids and qrels never enter generation or retrieval.
- Production backend errors are explicit; scripted output is available only through an explicit fixture/test selection and is labelled `fixture`.
- Official outputs are `{qid: {docid: float_score}}`; full scoring remains nDCG@10 and Recall@100 through `testbed.py score`.
- Free-text demo input never receives qrels or nDCG/Recall, even when it duplicates an official query.
- Do not commit model weights, BEIR data, caches, run files, synthetic `results.json`, empty PDFs, or fake video links.

---

### Task 1: Shared Search-R1 agent, BM25 retriever, and ranking protocol

**Files:**
- Create: `pairs/13-search-r1/search_r1.py`
- Create: `pairs/13-search-r1/tests/test_search_r1.py`
- Create: `pairs/13-search-r1/__init__.py`

**Interfaces:**
- Produces `AgentConfig`, `GenerationResult`, `SearchEvent`, `AgentResult`, `ScriptedBackend`, `TransformersBackend`, `BM25Retriever`, `format_prompt`, `parse_first_action`, `rrf_fuse`, and `run_search_agent`.
- `BM25Retriever.search(text, depth) -> dict[str, float]` returns score-ordered document ids using testbed-compatible preprocessing.
- `run_search_agent(question, retriever, backend, config) -> AgentResult` returns a ranking and trace without accepting qids or qrels.

- [ ] **Step 1: Write failing protocol tests**

```python
def test_search_then_answer_fuses_original_and_subquery():
    retriever = TinyRetriever({"original": {"d1": 9.0, "d2": 8.0}, "expanded": {"d2": 7.0, "d3": 6.0}})
    backend = ScriptedBackend(["<think>x</think><search>expanded</search>", "<think>y</think><answer>done</answer>"])
    result = run_search_agent("original", retriever, backend, AgentConfig(action_budget=4, retrieval_depth=3, fusion_depth=3, rrf_k=60))
    assert list(result.ranking) == ["d2", "d1", "d3"]
    assert [event.action for event in result.events] == ["search", "answer"]
```

Add focused tests for the first complete tag, invalid action accounting, blank and duplicate searches, exact no-search fallback, action-budget exhaustion, official information formatting, deterministic tie order, 101-item output, and absence of qid/qrels in the public core signature.

- [ ] **Step 2: Run the new test module and confirm RED**

Run: `python -m unittest discover -s pairs/13-search-r1/tests -p 'test_search_r1.py' -v`

Expected: import failure because `search_r1.py` does not exist.

- [ ] **Step 3: Implement immutable result/config types, parsing, prompt, and RRF**

```python
ACTION_RE = re.compile(r"<(search|answer)>(.*?)</\\1>", re.DOTALL)

def parse_first_action(text: str) -> tuple[str | None, str]:
    match = ACTION_RE.search(text)
    return (match.group(1), match.group(2).strip()) if match else (None, "")
```

Use the official prompt wording and `Doc {n}(Title: {title}) {text}` observation format. Preserve insertion order for tied scores and use ranks, never raw scores, for RRF.

- [ ] **Step 4: Implement testbed-compatible reusable BM25 and the agent loop**

Use `CountVectorizer().build_analyzer()`, English NLTK stopwords, Porter stemming, `BM25Okapi(k1=1.2, b=0.75)`, and `testbed.doc_texts`-equivalent first-200-word documents. Retrieve 101 for ranking, expose only three documents to the model, append each action/observation to one assistant prefix, and preserve original BM25 scores exactly when no unique valid search occurs.

- [ ] **Step 5: Implement production and scripted generation adapters**

The production adapter lazily imports torch/transformers, validates the exact model revision or local snapshot, selects `cuda`, `mps`, then `cpu`, applies FP16 only on accelerators, applies the chat template once, and returns through `GenerationResult`. Use stopping criteria for `</search>` and `</answer>` and include the matched closing tag in decoded text. The scripted adapter consumes a finite response list and always reports provenance `fixture`.

- [ ] **Step 6: Run tests and integration-check BM25 compatibility**

Run the unit module, then run a fixture comparison asserting identical ordered ids and approximately equal scores between `BM25Retriever` and `testbed.bm25_search` for two queries. Expected: all tests pass without network or model downloads.

- [ ] **Step 7: Commit Task 1**

```bash
git add pairs/13-search-r1/__init__.py pairs/13-search-r1/search_r1.py pairs/13-search-r1/tests/test_search_r1.py
git commit -m "feat: add Search-R1 ranking core"
```

### Task 2: Resumable `ir2-testbed` submission pipeline

**Files:**
- Create: `pairs/13-search-r1/method.py`
- Create: `pairs/13-search-r1/tests/test_method.py`
- Create: `pairs/13-search-r1/requirements.txt`
- Create: `pairs/13-search-r1/.gitignore`
- Create: `pairs/13-search-r1/README.md`
- Create: `pairs/13-search-r1/reproduce.ipynb`

**Interfaces:**
- Consumes `BM25Retriever`, `AgentConfig`, `TransformersBackend`, `ScriptedBackend`, and `run_search_agent` from Task 1.
- Produces atomic `runs/<dataset>.json`, append-only `traces/<dataset>.jsonl`, and CLI exit status that distinguishes complete runs from smoke runs.

- [ ] **Step 1: Write failing batch/resume tests**

```python
def test_resume_skips_completed_queries_and_finishes_in_dataset_order(tmp_path):
    save_atomic({"q1": {"d1": 1.0}}, tmp_path / "scifact.json")
    calls = []
    run_dataset("scifact", corpus, {"q1": "one", "q2": "two"}, backend, tmp_path, calls.append)
    assert calls == ["q2"]
    assert list(json.loads((tmp_path / "scifact.json").read_text())) == ["q1", "q2"]
```

Add tests for atomic replacement, corrupt/incompatible resume rejection, trace JSONL provenance, qrels never forwarded, incomplete `--limit` naming, all-query completeness validation, and ArguAna retaining 101 candidates before scoring.

- [ ] **Step 2: Run method tests and confirm RED**

Run: `python -m unittest discover -s pairs/13-search-r1/tests -p 'test_method.py' -v`

Expected: import failure because `method.py` does not exist.

- [ ] **Step 3: Implement testable batch functions and CLI**

Expose `save_atomic`, `load_resume`, `run_dataset`, and `validate_complete`. CLI flags include `--datasets`, `--model`, `--revision`, `--device`, `--runs-dir`, `--trace-dir`, `--resume`, `--limit`, and explicit `--fixture`. Load `(corpus, queries, _)` from `testbed.load` and discard the third element immediately. Save after every query via a sibling temporary file plus `Path.replace`.

- [ ] **Step 4: Add reproducibility and dependency artifacts**

`requirements.txt` pins minimum compatible transformers/torch/huggingface-hub versions in addition to the root requirements. `.gitignore` excludes runs, traces, model snapshots, and indexes. The README stays within ten operational lines and calls the existing scorer with `--against bm25`. The notebook contains executable cells importing `method.py`, running a one-query explicit fixture smoke test, showing its trace, and printing the exact live/full commands without embedding results.

- [ ] **Step 5: Verify submission behavior**

Run all Task 1-2 tests, `python pairs/13-search-r1/method.py --help`, a fixture smoke command into a temporary directory, and validate the resulting run shape with a tiny corpus. Confirm `git status --ignored` shows generated runs/traces ignored.

- [ ] **Step 6: Commit Task 2**

```bash
git add pairs/13-search-r1
git commit -m "feat: add resumable Search-R1 testbed method"
```

### Task 3: Demo comparison service, metrics, fixtures, and HTTP API

**Files:**
- Create: `pairs/13-search-r1/demo.py`
- Create: `pairs/13-search-r1/fixtures/demo.json`
- Create: `pairs/13-search-r1/tests/test_demo.py`

**Interfaces:**
- Consumes the shared agent and testbed baseline runs.
- Produces `DemoEngine.status()`, `DemoEngine.search(payload)`, `score_one`, `prepare`, and HTTP `GET /api/status`, `POST /api/search`, plus static routing.
- API results contain `mode`, `provenance`, `query`, per-method `status/source/latency_ms/ranking/metrics`, and Search-R1 `events`.
- Search payloads require a nonempty `methods` array drawn from `bm25`, `minilm`, `bge`, `rrf`, `ce`, and `search-r1` so the browser can request baselines and generation separately.

- [ ] **Step 1: Write failing engine and metric tests**

```python
def test_free_text_never_uses_labels_even_when_text_matches_known_query():
    response = engine.search({
        "dataset": "tiny", "mode": "free_text", "text": "known text", "top_k": 10, "methods": ["bm25", "search-r1"]
    })
    assert all(method["metrics"] is None for method in response["methods"].values())
    assert all(item["relevance"] == "unjudged" for method in response["methods"].values() for item in method["ranking"])
```

Add literal metric fixtures for graded nDCG@10, Recall@10, Recall@100, positions 10/11 and 100/101, multiple relevant documents, ArguAna self-removal, benchmark unknown qid, mixed mode fields, empty/unknown method selections, top-k display independence, single-method failure isolation, fixture provenance, and busy inference.

- [ ] **Step 2: Run demo tests and confirm RED**

Run: `python -m unittest discover -s pairs/13-search-r1/tests -p 'test_demo.py' -v`

Expected: import failure because `demo.py` does not exist.

- [ ] **Step 3: Implement pure scoring and response assembly**

`score_one` performs ArguAna self-removal, preserves ranking order using strict synthetic scores, and requests `ndcg_cut.10`, `recall.10`, and `recall.100` from pytrec_eval. Benchmark mode resolves the qid before running methods and applies qrels only after rankings return. Free-text mode never attempts qid/text reverse lookup.

- [ ] **Step 4: Implement live baseline and Search-R1 execution**

Reuse cached `testbed.baseline_run` for benchmark qids. For free text, provide query-time execution over preloaded BM25, MiniLM, BGE, RRF, and CE resources. Keep method-native scores labelled and unnormalized. Guard Search-R1 with a nonblocking lock; return a typed busy error without blocking status/static requests.

- [ ] **Step 5: Implement preparation, fixture engine, and HTTP validation**

`prepare` accepts explicit datasets/systems and materializes existing baseline caches. Fixture mode loads only `fixtures/demo.json`, performs no `testbed.load`, Hub call, or torch import, supports exactly three recorded presets, and rejects other free text. HTTP maps malformed input to 400, unknown qid to 404, busy to 429, unavailable live resources to 503, and unexpected errors to a generic 500 while logging details locally.

- [ ] **Step 6: Verify service behavior**

Run all Python tests and a loopback integration test that starts fixture mode on an ephemeral port, fetches `/api/status`, searches each preset, verifies static response remains available while the inference lock is held, and shuts down cleanly.

- [ ] **Step 7: Commit Task 3**

```bash
git add pairs/13-search-r1/demo.py pairs/13-search-r1/fixtures pairs/13-search-r1/tests/test_demo.py
git commit -m "feat: add Search-R1 comparison API"
```

### Task 4: Projection-ready web UI and classroom runbook

**Files:**
- Create: `pairs/13-search-r1/web/index.html`
- Create: `pairs/13-search-r1/web/styles.css`
- Create: `pairs/13-search-r1/web/app.js`
- Create: `pairs/13-search-r1/demo.md`
- Create: `pairs/13-search-r1/tests/test_web.py`

**Interfaces:**
- Consumes `/api/status` and `/api/search` from Task 3.
- Produces accessible benchmark/free-text controls, six-method summary, Search-R1 trace, side-by-side ranking comparison, and live/fixture provenance banner.

- [ ] **Step 1: Write failing static/UI contract tests**

Start the fixture server in a test and assert `/`, `/styles.css`, and `/app.js` return correct MIME types. Parse the HTML and assert labelled dataset/mode/query inputs, submit button, provenance region, metrics table, comparison selector, two ranking panels, trace region, and accessible live-status region. Assert JavaScript contains request-version and AbortController behavior through an exported small state helper exercised by Node when available; otherwise exercise response ordering through the Python API test harness.

- [ ] **Step 2: Run web tests and confirm RED**

Run: `python -m unittest discover -s pairs/13-search-r1/tests -p 'test_web.py' -v`

Expected: 404 or missing-file failures because web assets do not exist.

- [ ] **Step 3: Implement semantic HTML and responsive visual system**

Build a high-contrast 16:9 projection layout with a compact header/status strip, query controls, six-method metrics table, a wide two-column comparison, and collapsible Search-R1 trace. Use semantic labels, keyboard focus, reduced-motion handling, safe text rendering through `textContent`, and `N/A` copy explaining missing qrels.

- [ ] **Step 4: Implement client orchestration**

Fetch status at startup, switch benchmark/free-text payload shapes without mixed fields, run baseline group and Search-R1 requests so quick results render first, and discard aborted/late responses using a monotonically increasing request version. Allow switching the comparison baseline without rerunning. Never calculate metrics or relevance in JavaScript.

- [ ] **Step 5: Write the classroom runbook**

`demo.md` gives exact prepare, live, fixture, and browser commands; defines how to select hero/failure only after frozen full results; includes the backup wildcard qid from the committed fixture; states that free text has no qrels; gives a two-minute recording checklist but no fake link; and documents cold start, warm-up, network-off, and terminal fallback procedures.

- [ ] **Step 6: Verify UI and documentation**

Run the full test suite, launch the fixture server, inspect the page at desktop and narrow widths, exercise all three presets and a rejected unrecorded query, verify no browser console errors, and capture a screenshot for review. Run `git diff --check` and ensure no generated data or model artifacts are tracked.

- [ ] **Step 7: Commit Task 4**

```bash
git add pairs/13-search-r1/web pairs/13-search-r1/demo.md pairs/13-search-r1/tests/test_web.py
git commit -m "feat: add Search-R1 live demo UI"
```

### Task 5: Whole-feature verification and real-backend readiness report

**Files:**
- Modify if findings require: files created in Tasks 1-4
- Create: `pairs/13-search-r1/SMOKE_TEST.md`

**Interfaces:**
- Consumes every prior artifact.
- Produces fresh verification evidence and an honest table of what ran in fixture mode versus with the official checkpoint.

- [ ] **Step 1: Run the complete offline verification suite**

Run: `python -m unittest discover -s pairs/13-search-r1/tests -p 'test_*.py' -v`

Expected: every test passes with network disabled and no local checkpoint.

- [ ] **Step 2: Verify both CLI surfaces**

Run `method.py --help`, a temporary fixture batch, `demo.py --help`, fixture loopback requests, and the existing `testbed.py score --help`. Confirm fixture artifacts cannot be mistaken for a complete run and are outside tracked paths.

- [ ] **Step 3: Attempt a locked real-model smoke test when resources permit**

First inspect available disk and existing HF cache. If the locked checkpoint is absent, download it only to the ignored cache using the exact revision. Run one fixed SciFact question with `--device mps`, action budget four, and a prepared BM25 corpus; record model load success/failure, device/dtype, first valid action, latency, and peak-memory observation. Do not relabel a failure as fixture success and do not create `results.json` from one query.

- [ ] **Step 4: Record evidence without fabricated numbers**

`SMOKE_TEST.md` records commands, date, commit, environment, offline test counts, fixture provenance, and real-checkpoint outcome. If download or model load is blocked, state the blocker and exact command for the presentation machine. Include the Qwen Research License warning and links to Search-R1 Apache-2.0 code and the upstream checkpoint.

- [ ] **Step 5: Run repository hygiene checks**

Run `git diff --check`, `git status --short --ignored`, scan tracked files for absolute local paths and secrets, and confirm the original checkout's modified notebook remains unchanged. Review the spec requirement by requirement against the final diff.

- [ ] **Step 6: Commit Task 5**

```bash
git add pairs/13-search-r1/SMOKE_TEST.md
git commit -m "docs: record Search-R1 verification"
```
