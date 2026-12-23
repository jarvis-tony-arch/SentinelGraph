# Data card: LANL Comprehensive, Multi-Source Cyber-Security Events

> **Status:** the structure and processing rules below are final for Phase 2.
> Every volume, time and class-balance number is **pending**. They will be copied
> from `results/data/data_profile.md`, produced by `make ingest && make profile`
> on the real files. No number here is estimated or invented.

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

## Volume and class balance (pending real-data run)

| Metric | Value |
| --- | --- |
| Auth events written / rejected (by reason) | pending |
| Days present | pending |
| Events and unique accounts per account type | pending |
| Share of `?` per column | pending |
| Red-team events, unique users, first and last time | pending |
| Red-team events found verbatim in auth | pending |
| Positive accounts and account-days per policy | pending |
| Positive rate (account-days) per policy | pending |

## Known limitations and biases

- **Labels are incomplete: unlabeled does not mean benign.** The red-team file
  lists the activity LANL attributed to one red-team exercise. Other compromises,
  red-team actions that were not recorded, and real attackers would appear as
  "normal". Measured precision is therefore a lower bound.
- **Labels mark events, and we evaluate users and user-days.** A user-day counts
  as positive if it has at least one red-team event, even when most of that
  user's activity that day is legitimate.
- **Some red-team users may never appear in the auth log,** or only outside the
  study window. The profile counts these, and recall is reported against
  observable positives.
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
