# Search-R1 handoff

This folder contains the complete code handoff for adapting the locked Search-R1
3B PPO v0.2 checkpoint to the `ir2-testbed` corpora with BM25 retrieval and RRF.
It provides two deliverables: a resumable three-dataset ranking pipeline and a
localhost six-method classroom demo.

## Start here

| Goal | File or command |
|---|---|
| Understand the method | [`README.md`](README.md) |
| Rehearse without a model or network | `python3 pairs/13-search-r1/demo.py serve --fixture --port 8000` |
| Follow the classroom demo runbook | [`demo.md`](demo.md) |
| Review verified behavior and machine limits | [`SMOKE_TEST.md`](SMOKE_TEST.md) |
| Reproduce the fixture workflow | [`reproduce.ipynb`](reproduce.ipynb) |
| Run the offline tests | `python3 -m unittest discover -s pairs/13-search-r1/tests -p 'test_*.py' -v` |

## Repository-ready contents

- `search_r1.py`: locked prompt/action protocol, BM25 adapter, RRF, and model backend.
- `method.py`: resumable batch runs for SciFact, NFCorpus, and ArguAna.
- `demo.py`, `web/`, and `fixtures/`: live/fixture API and projection-ready UI.
- `tests/`: offline protocol, resume, metric, API, and browser-contract tests.
- `requirements.txt`: pair-specific dependency floors on top of the root requirements.

Generated datasets, model weights, run files, traces, caches, screenshots, and
`results.json` are deliberately excluded. A fixture result is never accepted as an
official testbed result.

## What is verified

- The full offline suite passes: 47 tests.
- The six-method fixture demo works end to end and clearly displays fixture provenance.
- The exact 13.6 GB checkpoint revision loads on CPU in float32.
- The method emits the official `{qid: {docid: score}}` run shape, retains 101
  candidates for ArguAna, and keeps qrels outside generation and retrieval.

## What remains before the course submission is complete

1. Run all 2,029 official queries on a practical CUDA or working MPS machine:

   ```sh
   python3 pairs/13-search-r1/method.py \
     --datasets scifact nfcorpus arguana --device cuda --resume
   ```

2. Confirm the run contains 300 SciFact, 323 NFCorpus, and 1,406 ArguAna queries,
   then create the official result:

   ```sh
   python3 testbed.py score pairs/13-search-r1/runs \
     --method "Search-R1+BM25" --pair 13-search-r1 --against bm25
   ```

3. Commit the resulting `pairs/13-search-r1/results.json` only after checking all
   three dataset entries. Keep the raw `runs/` and `traces/` local.
4. Replace the synthetic rehearsal examples with judged hero/failure query IDs chosen
   from the frozen full run, add a real fallback-recording link, and add the course
   slides/report when available.

## Current hardware blocker

On the verified Mac process, MPS was built but unavailable. CPU loaded the pinned
checkpoint in 3.17 seconds, but generating one token took 32.42 seconds and reached
the bounded timeout before a complete `<search>` or `<answer>` action. Do not use the
fixture demo or that one-query timeout to create `results.json`; continue on an
accelerated presentation machine using the commands above.
