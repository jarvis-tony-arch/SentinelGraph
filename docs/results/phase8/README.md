# Phase 8 results: retrieval over MITRE ATT&CK

Produced on a 16-core, 24 GB Windows laptop at commit 29e37a9 with the
optional rag extra (`requirements-rag.lock`, CPU PyTorch):

```bash
sentinelgraph attack-ingest      # ATT&CK Enterprise v20.2 -> data/attack/
sentinelgraph attack-evaluate    # -> results/attack/retrieval.md and .json
```

- `retrieval.md`: Recall@5, Hit@5 and MRR for BM25, dense, hybrid and
  hybrid + reranker on the 40-pair gold set, the paired differences, the
  rank of every pair in every mode, and the query built for each pair.
- `example_U636_d15.txt`, `example_U737_d29.txt`: `sentinelgraph
  attack-search --user U --day D` on two test-window red-team alerts from
  Phase 7. The query is built from the alert's top reasons and that day's
  authentication events.

All files are byte-identical to the command output (checked by SHA-256).
`retrieval.json` is not committed and holds the same numbers.

**The gold set is a draft.** `eval/attack_gold.yaml` was written by the
assistant and has not been reviewed yet (`reviewed: false`). Until it is,
these numbers measure retrieval against one author's mapping of behaviour
to techniques.

Corpus: 706 current techniques and sub-techniques (149 revoked and 12
deprecated were left out), 2,372 chunks, every technique with detection
guidance. Bundle SHA-256
`82ad877c34aa191782b1792af212b0efdd01c6bbe3d11fb570ad6765138bec49`; models
pinned to Hugging Face revisions (`configs/default.yaml`, `attack:`).

Runtime: ingest 1.9 s once the 47 MB bundle is downloaded. Evaluation
96 s, including 51 s to load both models and embed the 2,372 chunks (cached
afterwards); peak memory 1.2 GB.
