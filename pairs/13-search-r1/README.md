# Search-R1 on the IR2 testbed

1. From the repository root, install dependencies with `python -m pip install -r pairs/13-search-r1/requirements.txt`.
2. Install English stopwords with `python -m nltk.downloader stopwords`.
3. Rank SciFact, NFCorpus, and ArguAna with `python pairs/13-search-r1/method.py --datasets scifact nfcorpus arguana --device auto`.
4. To continue an interrupted run, repeat its command with `--resume` and the same output directories. A retry may append another trace for a query whose checkpoint write failed.
5. After a full run exits 0, score with `python testbed.py score pairs/13-search-r1/runs --method "Search-R1+BM25" --pair 13-search-r1 --against bm25`.
6. For one live smoke query, use `python pairs/13-search-r1/method.py --datasets scifact --device auto --limit 1`.
7. For one offline fixture query, use `python pairs/13-search-r1/method.py --datasets scifact --fixture --limit 1`.
8. Successful smoke runs exit 3 and use `.smoke.json` or `.fixture.json` filenames. Browse the matching JSONL files in `pairs/13-search-r1/traces` or execute `reproduce.ipynb`.
