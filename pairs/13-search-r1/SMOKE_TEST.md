# Search-R1 verification · 2026-11-29

Implementation tested at `58b6ef6c6b1d41da84827cb367699f5ebc665322`. All 47 offline tests passed. The fixture batch and six-method HTTP comparison ran end to end. The official checkpoint loaded on CPU and generated one token before the time limit. A complete model action and a judged, three-dataset evaluation remain unverified.

## Environment

macOS 14.6.1 (23G93), arm64, Python 3.12.5, PyTorch 2.9.1, Transformers 4.57.6, huggingface-hub 0.36.2, Node v24.14.0. The filesystem had 52 GiB available. The three cached safetensors shards totaled 13,588,463,912 bytes. Real-model commands used the exact local Hub snapshot with Hugging Face offline mode enabled.

## Batch, demo and scorer

Run these commands from the repository root. The complete suite used a new empty Hub cache. The default sandbox denied loopback binding with `PermissionError: [Errno 1] Operation not permitted`. With local socket access approved, the same suite ran **47 tests in 3.061 seconds**, with zero failures or skips. The HTTP tests fetched the page, CSS and JavaScript, and Node checked stale client requests. The tests cover tagged actions, BM25 parity, RRF, resume and trace recovery, per-query scoring, free-text isolation, and API errors.

```sh
scratch=$(mktemp -d)
HF_HOME="$scratch/offline-hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3 -m unittest discover -s pairs/13-search-r1/tests -p 'test_*.py' -v
python3 pairs/13-search-r1/method.py --help
python3 pairs/13-search-r1/demo.py --help
python3 pairs/13-search-r1/demo.py prepare --help
python3 pairs/13-search-r1/demo.py serve --help
python3 testbed.py score --help
python3 pairs/13-search-r1/method.py --datasets scifact --fixture --limit 1 \
  --runs-dir "$scratch/runs" --trace-dir "$scratch/traces"
```

All five help commands exited 0. The batch fixture exited **3**, saved `fixture-1`, and wrote only `scifact.fixture.json` and `scifact.fixture.jsonl` in the specified output directories. It used three synthetic documents from `method.py` and two scripted events, a search for “wetland habitats” followed by an answer. The trace recorded both provenance and run type as `fixture`. Executing the code cells of `reproduce.ipynb` independently reproduced the fixture and passed its assertions.

Pointing the shared scorer at the temporary fixture directory skipped all three official dataset filenames. It exited 0 and wrote metadata with an empty `datasets` object to an explicitly temporary output. That behavior makes the presence of a scorer output file insufficient evidence of completion. Use the full-run command below and check the three dataset entries before reporting scores.

The explicit server check launched `python3 pairs/13-search-r1/demo.py serve --fixture --port 0` and used the assigned loopback port, 61708. It required the same loopback permission. These requests exercised synthetic records from `fixtures/demo.json` through the actual HTTP handler.

| HTTP request | Observed |
| --- | --- |
| GET `/api/status` | 200, fixture provenance, three presets and six methods |
| POST `/api/search`, benchmark qid `fixture-hero` | 200, six successful fixture rankings, Search-R1 search → search → answer |
| POST `/api/search`, free text “Which walking route avoids the main traffic corridor?” | 200, six successful fixture rankings, Search-R1 search → answer |

Both POST requests used dataset `fixture`, all six methods and `top_k=3`. Every method returned null metrics and unjudged documents. To repeat on port 8000, run the fixture server in one terminal and use the following in another.

```sh
curl -fsS http://127.0.0.1:8000/api/status
curl -fsS http://127.0.0.1:8000/api/search -H 'Content-Type: application/json' \
  -d '{"dataset":"fixture","mode":"benchmark","qid":"fixture-hero","methods":["bm25","minilm","bge","rrf","ce","search-r1"],"top_k":3}'
curl -fsS http://127.0.0.1:8000/api/search -H 'Content-Type: application/json' \
  -d '{"dataset":"fixture","mode":"free_text","text":"Which walking route avoids the main traffic corridor?","methods":["bm25","minilm","bge","rrf","ce","search-r1"],"top_k":3}'
```

## Official checkpoint

The two attempts used SciFact qid `1`, “0-dimensional biomaterials show inductive properties.” The local SciFact corpus contained 5,183 documents and 300 test queries. BM25 indexed the corpus with the testbed settings. Both attempts allowed four actions, up to three passages per search, retrieval/fusion depth 101 and RRF k=60.

```sh
model=PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2
rev=1f8407f4b3723c8934e6ef4df0d9dea5391b9d59
snapshot=$(python3 -c 'from huggingface_hub import snapshot_download; import sys; print(snapshot_download(sys.argv[1], revision=sys.argv[2], local_files_only=True))' "$model" "$rev")
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 pairs/13-search-r1/method.py \
  --datasets scifact --device mps --model "$snapshot" --revision "$rev" --limit 1 \
  --runs-dir "$scratch/mps-runs" --trace-dir "$scratch/mps-traces"
```

| Measurement | MPS attempt | Bounded CPU attempt |
| --- | --- | --- |
| Device and load | PyTorch reported MPS built but unavailable in the test process. Exit 1 before weight load. No dtype selected. | Pinned model and tokenizer loaded on CPU, float32, in 3.17 s. |
| Generation | No generation or valid action. | Greedy decoding, 64 new tokens maximum per action, 25 s generation limit, 140 s outer limit. One token in 32.42 s, stop reason `timeout`. |
| Retrieval and answer | No trace or output ranking. | Zero valid searches, zero duplicate searches, one timed-out event and zero answers. Returned the original BM25 top 101. |
| Elapsed and memory | 7.40 s CLI wall time. Peak RSS unavailable because the sandbox denied the timing utility's sysctl call. | 32.43 s agent call, 41.00 s child wall time. macOS child peak RSS was 3,294,855,168 bytes (3.07 GiB), measured with `getrusage(RUSAGE_CHILDREN)` after exit. |

The CPU harness called the production `TransformersBackend.load()` and `run_search_agent()` directly to apply smoke-specific decoding limits. The generation time limit was checked after the first decoding step. One timed-out query gives no warm latency or full-run completion-rate estimate. The process exited normally and produced no scored output. No second CPU attempt was made.

Equivalent bounded CPU invocation, with the variables above and the local SciFact corpus prepared:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=pairs/13-search-r1 \
  python3 - "$snapshot" "$rev" <<'PY'
import subprocess
import sys

worker = """
import sys
from method import _load_live_dataset
from search_r1 import AgentConfig, BM25Retriever, TransformersBackend, run_search_agent
corpus, queries = _load_live_dataset('scifact')
retriever = BM25Retriever(corpus)
backend = TransformersBackend(sys.argv[1], sys.argv[2], 'cpu')
backend.load()
config = AgentConfig(action_budget=4, max_new_tokens=64, temperature=0, generation_timeout_s=25)
result = run_search_agent(queries['1'], retriever, backend, config)
print(backend.device, backend.dtype, result.stop_reason, len(result.ranking))
for event in result.events:
    print(event.step, event.action, event.status, event.value, event.generation)
"""
subprocess.run([sys.executable, "-c", worker, *sys.argv[1:]], check=True, timeout=140)
PY
```

## Continue on the presentation machine

Install the pair dependencies and NLTK English stopwords as described in the [pair README](README.md). On a CUDA machine, repeat the pinned single-query smoke with standard decoding, then inspect the trace for the first valid search or answer. On an MPS-capable Mac set `device=mps`. The method uses the pinned upstream checkpoint by default and will fetch missing files on a connected machine.

```sh
device=cuda
scratch=$(mktemp -d)
python3 pairs/13-search-r1/method.py --datasets scifact --device "$device" --limit 1 \
  --runs-dir "$scratch/runs" --trace-dir "$scratch/traces"
python3 -m json.tool --json-lines "$scratch/traces/scifact.smoke.jsonl"
```

A completed smoke writes its trace and exits 3. For the judged submission use the full-run exit status to gate scoring. Live classroom serving additionally requires the prepared baselines. The [demo guide](demo.md) includes the offline rehearsal and browser workflow.

```sh
python3 pairs/13-search-r1/method.py --datasets scifact nfcorpus arguana --device "$device" --resume && \
  python3 testbed.py score pairs/13-search-r1/runs --method 'Search-R1+BM25' --pair 13-search-r1 --against bm25
python3 pairs/13-search-r1/demo.py prepare --datasets scifact --systems bm25 minilm bge rrf ce
python3 pairs/13-search-r1/demo.py serve --dataset scifact --device "$device" --port 8000
```

## Repository and upstream

`git diff --check` passed. `git status --short --ignored` identified the local datasets, baseline runs, bytecode and work ledger as ignored. A tracked-file scan found no local home paths or common credential/private-key patterns in the Search-R1 change. A pre-existing local path appears in the unrelated GPL environment file. The pair includes the hand-authored fixture JSON. Generated runs, traces, weights, datasets, benchmark results, screenshots and PDFs are absent from the pair's tracked files. The shared scorer has no diff from the recovery base.

Recovery preserved the original checkout's modified notebook by using this isolated worktree. Its original working copy was unavailable for a direct byte comparison.

Search-R1 code is available under Apache-2.0. The official weights derive from Qwen2.5-3B, which uses the Qwen Research License. Review the weight license before deployment or redistribution. [Search-R1 source and license](https://github.com/PeterGriffinJin/Search-R1) · [Pinned upstream checkpoint](https://huggingface.co/PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2/tree/1f8407f4b3723c8934e6ef4df0d9dea5391b9d59) · [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B/blob/main/LICENSE)
