# Phase 9 results: investigation agent

Real LANL data, test window (days 15-29), **offline template provider**, on a
16-core, 24 GB Windows laptop. Reproduce with:

```bash
make agent-evaluate          # = sentinelgraph agent-evaluate
```

| File | What it is |
| --- | --- |
| [`agent_eval.md`](agent_eval.md) / [`agent_eval.json`](agent_eval.json) | Citation validity, numeric consistency, status, severity, cost and latency over all 750 test alerts |
| [`example_U66_d15.md`](example_U66_d15.md) | A high-severity report (rank 3 on day 15, one anomalous hop) |
| [`example_U4453_d16_insufficient.md`](example_U4453_d16_insufficient.md) | A weak-signal alert reported as insufficient evidence |
| [`../../../eval/reports_to_label.csv`](../../../eval/reports_to_label.csv) | 30 sampled reports for human labelling (`technique_correct`, `faithful`, `actionable` left empty) |

## What the numbers say

| | First draft | Final report |
| --- | --- | --- |
| Passed the post-check | 750 of 750 | 750 of 750 |
| Event-ID citation validity | 100% (3,619 of 3,619) | 100% (3,619 of 3,619) |
| ATT&CK citation validity | 100% (2,145 of 2,145) | 100% (2,145 of 2,145) |
| Numeric consistency | 100% (14,624 of 14,624) | 100% (14,624 of 14,624) |

- 35 alerts had a weak signal (no high reason rarer than the top 1% of
  fit-window user-days, and no anomalous hop); all 35 reports say
  "insufficient evidence".
- Severity: low 35, medium 609, high 106, critical 0.
- 14 reports are on red-team user-days, all validated (counted for
  evaluation only; nothing in the agent reads the labels).
- Latency: mean 3.4 s, median 3.8 s, p95 5.1 s per report; cost $0.
- Whole run: 44 min (2,635 s), peak memory 2.9 GB. Most of the time is
  reading each alert day's events from Parquet and running the cross-encoder.

**Read these 100% rates for what they are.** The template provider is not a
language model. It calls the four tools in a fixed order and copies their
outputs into the report, so by construction it cites only what the tools
returned. These rates show that the tools, the event IDs, the loop and the
post-check agree with one another on real data. They say nothing about how
faithful a language model would be. That needs a real-provider run (below),
whose first-draft column is the measurement that matters.

## Known weaknesses visible in the reports

- **Technique mapping is the weak part.** The template takes the top
  retrieval hits as they are. For U66 on day 15 (190,104 events, 2 failures)
  it lists three Brute Force techniques, because the query mentions failures.
  The human `technique_correct` labels are meant to measure this.
- Severity follows a fixed rule (rank, rarity, hops), not judgement.
- "1.0× this user's median" sits next to "top 0.017% of fit-window
  user-days": the account is always this extreme. Phase 7 called these
  habitual alerts (41% of test alerts); the template reports them at medium
  severity rather than discounting them.

## Running a real provider

The SDKs are in the optional `agent` extra (`make setup-agent`). Each run of
a paid provider costs money; `agent_eval.md` reports the total.

```bash
# Anthropic (default model claude-opus-5-6)
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
SENTINELGRAPH_AGENT__PROVIDER=anthropic sentinelgraph agent-evaluate --limit 30 --output-dir results/agent_anthropic --no-labels

# OpenAI
SENTINELGRAPH_AGENT__PROVIDER=openai SENTINELGRAPH_AGENT__MODEL=<model> sentinelgraph agent-evaluate --limit 30 --output-dir results/agent_openai --no-labels

# Ollama (local, OpenAI-compatible endpoint on localhost:11434)
SENTINELGRAPH_AGENT__PROVIDER=ollama SENTINELGRAPH_AGENT__MODEL=<model> sentinelgraph agent-evaluate --limit 30 --output-dir results/agent_ollama --no-labels
```

Notes on the Anthropic provider:

- Server-side refusal fallbacks are on by default
  (`SENTINELGRAPH_AGENT__ANTHROPIC_FALLBACKS=false` turns them off).
- Claude Opus 5.6 needs 30-day data retention; an organisation under zero
  data retention should set `SENTINELGRAPH_AGENT__MODEL=claude-opus-5-5`.
- Effort is `medium` by default (`SENTINELGRAPH_AGENT__EFFORT`).

To label a real provider's reports instead of the template's, drop
`--no-labels` and point `--label-file` at a new sheet; a sheet that already
has labels is never overwritten.

## Scoring the human labels

Fill `technique_correct`, `faithful` and `actionable` with `y` or `n`, then:

```bash
make agent-labels            # = sentinelgraph agent-score-labels
```

It writes the rate and Wilson interval of each column to
`results/agent/human_labels.md`.
