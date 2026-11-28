# Search-R1 Testbed Submission and Live Demo Design

## Goal

Deliver two independently usable artifacts under `pairs/13-search-r1`: a reproducible
`ir2-testbed` ranking submission and a localhost classroom demo comparing Search-R1
with the repository's five baselines. Both artifacts call one shared Search-R1 agent
and ranking implementation so the demo cannot silently differ from the scored method.

## Experiment being reported

This is a transfer experiment, not a reproduction of Search-R1's Wikipedia QA result.
The fixed official checkpoint
`PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2` at revision
`1f8407f4b3723c8934e6ef4df0d9dea5391b9d59` is used as an adaptive query policy over
each BEIR corpus in `ir2-testbed`. BM25 is the shared retrieval backend: the original
query and each unique model-generated `<search>` query produce rankings; only the top
three documents are shown to the model; the original and generated-query rankings are
fused with reciprocal-rank fusion using `k=60`.

The primary comparison is Search-R1+BM25 versus BM25 because both share the same
retriever. MiniLM, BGE-small, BM25+MiniLM RRF, and BM25 top-100 plus cross-encoder are
reported as external reference baselines. The scored outputs remain document rankings;
the checkpoint's final `<answer>` is retained in traces but is never treated as a
document score.

## Shared Search-R1 core

The core owns no qids or qrels. It accepts only a question string, a callable retriever,
and immutable configuration, and returns a final document run plus a structured trace.
The official inference prompt and tokenizer chat template are applied once at the start.
Each generation action consumes one of four default actions. A valid `<search>` action
causes BM25 retrieval, inserts the top three passages in the official
`<information>Doc n(Title: ...) ...</information>` format, and continues if budget
remains. A valid `<answer>` ends the trajectory. Invalid, truncated, timed-out, or
budget-exhausted actions are recorded explicitly.

The ranking always starts from the original BM25 ranking. Unique generated queries add
rankings in action order. Rankings are fused deterministically with RRF `k=60`; at most
101 documents are retained so ArguAna still has 100 after the scorer removes the query
document. If no valid search is produced, the returned ranking is byte-for-byte
equivalent in ids and scores to the original BM25 run. Duplicate or blank searches do
not add another ranking but remain visible in the trace.

Generation backends implement one interface returning generated text, stop reason,
matched stop string, token count, and latency. The production backend uses Transformers,
loads the locked checkpoint (or a user-supplied local snapshot), chooses CUDA then MPS
then CPU for `auto`, uses FP16 on MPS/CUDA, batch size one, and stops on the first complete
`</search>` or `</answer>`. A deterministic scripted backend exists only for automated
tests and an explicitly labelled `--fixture` fallback. Production errors never fall back
to scripted output.

## Submission pipeline

`method.py` loads each requested testbed corpus without passing qrels into the core,
builds one reusable BM25 index, runs every official test query, and writes
`runs/<dataset>.json` in `{qid: {docid: float_score}}` form. It checkpoints after every
query, writes JSONL traces separately, resumes without repeating completed qids, and
requires all queries before a run is considered complete. The normal command evaluates
SciFact, NFCorpus, and ArguAna. A `--limit` option is explicitly labelled smoke-only and
cannot be scored as a complete run.

The repository's unchanged `testbed.py score` produces the official `results.json` with
nDCG@10, Recall@100, paired tests, and confidence intervals against BM25. Runs, caches,
model snapshots, and dense indexes remain ignored. The pair folder supplies a ten-line
run README, dependency file, a reproducibility notebook, method source, tests, demo
instructions, and the generated result when a full production run has actually
completed. No fabricated or fixture-derived `results.json` is committed.

## Live demo pipeline

The demo is a Python standard-library `ThreadingHTTPServer` bound to `127.0.0.1`, serving
same-origin HTML, CSS, JavaScript, and JSON APIs. A preparation command downloads the
selected BEIR data and materializes the five baseline runs/caches before class. Startup
loads the selected dataset, BM25 index, baseline models/caches, and the Search-R1 backend
once. Exactly one Search-R1 inference may run at a time; a concurrent request receives
HTTP 429 while static files and status remain responsive.

The browser has two strict modes. Benchmark mode accepts an official qid, retrieves its
official query text, and may show per-query nDCG@10, Recall@10, and Recall@100 computed
after ranking and ArguAna self-removal. Free-text mode accepts arbitrary text and returns
rankings, heterogeneous method-native scores, latency, and the Search-R1 trace, but all
relevance labels and evaluation metrics are `N/A` even when the text equals an official
query. The UI never normalizes incomparable raw BM25, cosine, cross-encoder, and RRF
scores into a common quality scale.

The browser launches the five baselines and Search-R1 through separate requests so
baseline columns can render while generation continues. It shows a compact six-method
metric/latency table and side-by-side Search-R1 versus a selectable baseline. The same
`POST /api/search` endpoint accepts an explicit `methods` array and rejects unknown or
empty selections. Each method result includes title,
snippet, raw score, rank, and relevance status. Hero, failure, and backup wildcard
presets are benchmark qids selected only after full evaluation; a live audience wildcard
uses free-text mode. Client request versions prevent late responses from overwriting a
new query.

An explicit fixture server uses committed small synthetic records and scripted traces so
the presentation flow can be rehearsed with no network, model, or BEIR data. Every page
and response displays `fixture` or `live` provenance. Fixture mode cannot answer arbitrary
free text and cannot generate or overwrite official results.

## Metrics and fairness

Official submission metrics remain exactly nDCG@10 and Recall@100 from `testbed.py`.
The demo's additional Recall@10 is calculated from the same postprocessed ranking and
qrels. Qrels are consulted only after every method has produced its ranking. Display
`top_k` affects rendering only, never metrics. Missing, timed-out, incomplete, or fixture
methods show `N/A`, not zero.

The protocol and report disclose model revision, device/dtype, decoding parameters,
action budget, observation depth, retrieval depth, RRF constant, number of searches,
invalid/duplicate actions, completion rate, cold/warm latency, and failures. Test queries
or qrels must not select prompts, tune RRF, train the model, or tune retrieval. Preset
selection happens after the frozen full run and is presentation-only.

## Failure handling

Model load, generation, data, and baseline failures have typed user-visible errors.
Incremental batch files are written atomically so interruption preserves prior queries.
The demo isolates method failures, returns HTTP 400 for malformed mode/input, 404 for an
unknown benchmark qid, 429 for a busy model, and 503 for unavailable resources. Network
and model download are never attempted implicitly by fixture mode.

## Verification

Unit tests use injected deterministic generators and tiny corpora. They prove official
tag parsing, action accounting, duplicate handling, exact BM25 fallback, deterministic
RRF, ArguAna depth, atomic resume, qrels isolation, single-query metrics, strict free-text
semantics, API validation, busy handling, and fixture provenance. An integration test
compares the pair's BM25 retriever against `testbed.bm25_search` on the same fixture. A
real-model smoke test is separate and records the locked revision, selected device,
generated events, latency, and peak-memory outcome; it is never replaced by scripted
evidence.

## Non-goals

This work does not retrain Search-R1, reproduce the paper's answer EM table, use the
Wiki-18/E5 index, modify the repository's shared scorer, or claim that BEIR transfer
scores are original Search-R1 results. Slides, the course report, and the fallback video
are presentation artifacts outside the requested code implementation; their expected
paths and recording checklist are documented but empty PDFs or fake links are not
created.
