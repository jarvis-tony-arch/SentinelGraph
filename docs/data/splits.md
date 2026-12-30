# Candidate time splits (LANL, real data)

Output of `sentinelgraph splits` on the full ingest (commit `bfebf6e`, 58 days).
Re-run with, for example:

```bash
sentinelgraph splits --split fit:0-7 --split validate:8-14 --split test:15-29
```

## Proposed (B)

| Split | Days | Auth events | Red-team events | Red-team users | Red-team user-days | Users new to this split |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 0-7 | 133,093,586 | 50 | 7 | 13 | 7 |
| validate | 8-14 | 126,483,236 | 613 | 91 | 120 | 88 |
| test | 15-29 | 249,277,278 | 86 | 39 | 48 | 9 |

## Alternative (A)

| Split | Days | Auth events | Red-team events | Red-team users | Red-team user-days | Users new to this split |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fit | 0-11 | 198,793,234 | 338 | 51 | 59 | 51 |
| validate | 12-19 | 134,862,784 | 351 | 69 | 88 | 50 |
| test | 20-29 | 175,198,082 | 60 | 26 | 34 | 3 |

## Study window vs the rest

| Split | Days | Auth events | Red-team events | Red-team users | Red-team user-days | Users new to this split |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| window | 0-29 | 508,854,100 | 749 | 104 | 181 | 104 |
| after | 30-57 | 542,576,359 | 0 | 0 | 0 | 0 |

Note: this run used the `splits` module code piped into the laptop's environment
at commit `bfebf6e` (the command was added in the next commit); the counting code
is identical.
