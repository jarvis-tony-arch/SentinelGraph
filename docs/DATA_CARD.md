# Data card: LANL Comprehensive, Multi-Source Cyber-Security Events

> **Status:** complete for Phase 2. Every number below comes from
> [`docs/data/data_profile.md`](data/data_profile.md) and the ingest manifests in
> [`docs/data/`](data/), produced by `make ingest && make profile` on the full
> LANL files (commit `bfebf6e`, 23 December 2026). Re-run those two commands to
> reproduce them.

## Source

| Item | Value |
| --- | --- |
| Name | Comprehensive, Multi-Source Cyber-Security Events |
| Publisher | Los Alamos National Laboratory (LANL), Advanced Research in Cyber Systems |
| Page | <https://csr.lanl.gov/data/cyber1/> |
| Citation | A. D. Kent, "Comprehensive, Multi-Source Cyber-Security Events," Los Alamos National Laboratory, 2015. doi:10.17021/1179829 |
| Licence | Listed as **CC0** (copyright waived) on the LANL page, according to search results. The page itself could not be opened from the build environment; **confirm on the page before redistributing anything** (relevant to the Phase 11 public demo). |
| Access | Download form on the LANL page, which asks how the data will be used |
| Coverage | 58 consecutive days of de-identified events from LANL's corporate internal network |
| Files used here | `auth.txt.gz` (authentication events) and `redteam.txt.gz` (red-team ground truth). The other sources (`proc`, `flows`, `dns`) are not used. |

## Fields

### `auth.txt.gz`

| Raw position | Column name here | Meaning |
| --- | --- | --- |
| 1 | `timestamp` | Seconds since the start of the collection period |
| 2 | `source_user` | `user@domain` that initiated the authentication |
| 3 | `destination_user` | `user@domain` being authenticated as |
| 4 | `source_computer` | Computer where the authentication started |
| 5 | `destination_computer` | Computer being authenticated to |
| 6 | `authentication_type` | e.g. Kerberos, NTLM, Negotiate; `?` if unknown |
| 7 | `logon_type` | e.g. Network, Interactive, Service; `?` if unknown |
| 8 | `authentication_orientation` | e.g. LogOn, LogOff, TGS, TGT |
| 9 | `status` | `Success` or `Fail` |

Columns added at ingest: `source_account_type`, `destination_account_type` (see
[Account types](#account-types)) and the `day` partition (`timestamp // 86400`).

### `redteam.txt.gz`

| Raw position | Column name here | Meaning |
| --- | --- | --- |
| 1 | `timestamp` | Seconds since the start of the collection period |
| 2 | `user` | Compromised `user@domain` used by the red team |
| 3 | `source_computer` | Computer the red team authenticated from |
| 4 | `destination_computer` | Computer the red team authenticated to |

Columns added at ingest: `day` and `account_type`.

## Processing (`sentinelgraph ingest`)

| Step | Rule |
| --- | --- |
| Parsing | Every field is read as text. A row with the wrong number of fields is rejected (`field_count`). |
| Validation (pandera) | `timestamp` must be digits; `status` must be `Success` or `Fail`; no field may be empty. Each rejected row is counted once, under the first failing column. |
| Unknown values | `?` is a valid value and is kept as its own category. It is never converted to missing. |
| Ordering | Out-of-order timestamps are counted, not dropped. The early stop at `end_day` assumes time order, and the count shows whether that holds. |
| Output | `data/parquet/auth/day=<d>/part-0.parquet` (zstd), `data/parquet/redteam.parquet` |
| Audit trail | `manifest_auth.json` and `manifest_redteam.json` (counts, rejects by reason, runtime, peak memory, config, git commit) and up to 1,000 sample rejects per file |

### Account types

| Type | Rule | Example |
| --- | --- | --- |
| `machine` | Name ends with `$` | `C625$@DOM1` |
| `anonymous` | `ANONYMOUS LOGON` | `ANONYMOUS LOGON@C586` |
| `system` | Built-in service account (configurable list) | `SYSTEM@C123`, `LOCAL SERVICE@C9` |
| `user` | Name matches `^U\d+$` (configurable) | `U66@DOM1` |
| `other` | Anything else, kept and reported | |

Three filtering policies are compared in the profile: `all_accounts`,
`exclude_machine_anonymous` (keeps `user`, `system` and `other`) and `users_only`.

## Volume and class balance

| Metric | Value |
| --- | --- |
| Raw `auth.txt.gz` | 7,626,505,158 bytes (7.1 GiB) |
| Auth events written / rejected | 1,051,430,459 / 0 (no malformed rows of any kind) |
| Out-of-order timestamps | 0 |
| Days present | 58 (days 0-57), 13.1 M to 25.0 M events per day |
| Failure rate | 1.22% overall; see the drift note below |
| Unique computers | 17,666 |
| Share of `?` | `authentication_type` 55.5%, `logon_type` 14.0%, other columns 0% |
| Red-team events / rejected | 749 / 0 |
| Red-team users | 104, all of type `user` |
| Red-team time span | 150,885 s to 2,557,047 s (day 1.75 to day 29.60) |
| Red-team computers | 4 source, 301 destination |
| Red-team events found verbatim in auth | 735 of 749 (98.1%) |
| Events per red-team user | median 3, max 118 |
| Active days per red-team user | median 1, max 13 |

### By source account type

| Type | Events | Unique accounts | Account-days |
| --- | ---: | ---: | ---: |
| user | 341,692,445 | 30,342 | 596,172 |
| machine | 633,193,503 | 17,586 | 578,284 |
| anonymous | 33,534,047 | 12,449 | 119,472 |
| system | 43,010,464 | 20,176 | 310,572 |
| other | 0 | 0 | 0 |

`system` and `anonymous` accounts carry a computer as their domain
(`SYSTEM@C123`), so each computer counts as a separate account. No account fell
into `other`: every name matched one of the four rules.

### Class balance under each filtering policy

| Policy | Accounts | Positive accounts | Account-days | Positive account-days | Positive rate (account-days) |
| --- | ---: | ---: | ---: | ---: | ---: |
| all_accounts | 80,553 | 104 | 1,604,500 | 181 | 0.0113% |
| exclude_machine_anonymous | 50,518 | 104 | 906,744 | 181 | 0.0200% |
| users_only | 30,342 | 104 | 596,172 | 181 | 0.0304% |

Every red-team user appears in the auth log, so no policy loses a positive.
`users_only` removes 62% of accounts and 63% of account-days at no cost in
positives, which is why it is the detection population (see `DESIGN.md`).
About 1 account-day in 3,300 is positive: precision at low alert budgets is the
metric that matters.

### Time structure
- **Weekly cycle.** Pairs of quiet days (for example days 3-4, 10-11, 17-18)
  have roughly half the active accounts of busy days. These look like weekends;
  features and baselines must allow for it.
- **Red team** is active on 18 of days 1-29, with bursts on day 8 (273 events,
  45 users) and day 12 (209 events, 39 users). Nothing after day 29.
- **Only one day (day 0) comes before the first red-team event,** so no clean
  attack-free history exists for a fit window.
- **Failure-rate drift.** The failure rate is 0.62% over days 0-29, 0.86% over
  days 30-39 and 2.21% over days 40-57 (peak 3.47% on day 46). Something in
  the network changed around day 40. It is outside the study window, but any
  later use of those days must account for it.

## Known limitations and biases

- **Labels are incomplete: unlabeled does not mean benign.** The red-team file
  lists the activity LANL attributed to one red-team exercise. Other compromises,
  red-team actions that were not recorded, and real attackers would appear as
  "normal". Measured precision is therefore a lower bound.
- **Labels mark events, and we evaluate users and user-days.** A user-day counts
  as positive if it has at least one red-team event, even when most of that
  user's activity that day is legitimate.
- **14 of 749 red-team events have no exact match in the auth log** (same
  time, user, source and destination). All 104 users do appear, so this
  affects event-level matching only.
- **One exercise, one organisation.** The red team's techniques and LANL's
  network and habits limit how far results generalise.
- **Failed authentications are filtered at source.** According to the LANL
  description (as quoted in search results), failures are only included for
  users who also have a successful authentication somewhere in the data, so
  failure-based features miss accounts that only ever fail.
- **De-identification** replaces names with codes (`U123`, `C456`). There are
  no roles, departments or hostnames, so peer groups must be inferred from
  behaviour.
- **Automated accounts dominate volume.** Machine, anonymous and service
  accounts are kept and labelled rather than dropped, and the profile reports
  how each filtering policy changes user counts and positives.

## Intended use

Research and education on unsupervised detection of compromised accounts and
lateral movement. Labels are used only to evaluate. The data must not be used to
attempt re-identification of LANL staff or systems.
