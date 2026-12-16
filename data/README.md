# Data

| Folder | Contents | Tracked in git |
| --- | --- | --- |
| `raw/` | Original LANL dataset files | No (too large, and subject to LANL's terms) |
| `processed/` | Pipeline outputs: reports, scores and models | No |

The synthetic test dataset lives in `tests/fixtures/`. See the end of this file.

## LANL dataset

Source: [Comprehensive, Multi-Source Cyber-Security Events](https://csr.lanl.gov/data/cyber1/)
from Los Alamos National Laboratory: 58 consecutive days of de-identified enterprise
network data. Downloading it requires accepting LANL's terms.

Put these files in `data/raw/`:

| File | Format |
| --- | --- |
| `auth.txt.gz` | `time,src_user@domain,dst_user@domain,src_computer,dst_computer,auth_type,logon_type,auth_orientation,Success/Fail` |
| `redteam.txt.gz` | `time,user@domain,src_computer,dst_computer` |

Example `auth.txt` lines:

```
1,ANONYMOUS LOGON@C586,ANONYMOUS LOGON@C586,C1250,C586,NTLM,Network,LogOn,Success
1,C101$@DOM1,C101$@DOM1,C988,C988,?,?,LogOff,Success
```

- `time` is in seconds from the start of the collection period.
- Accounts ending in `$` are computer accounts.
- `?` marks a missing value.

Phase 2 will measure the files' real volume, time ranges and red-team statistics
and record them in `docs/DATA_CARD.md`.

## Synthetic fixture

`tests/fixtures/auth_synthetic.txt.gz` and `redteam_synthetic.txt.gz` are generated
by `sentinelgraph make-synthetic`. Generation is deterministic: the same seed gives
byte-identical files, and a test checks this. The fixture contains about 27,000 events
over 3 days, covering:

- 300 ordinary users
- 80 machine accounts and anonymous logons
- 3 noisy-but-benign users
- 5 red-team accounts that perform lateral movement and credential guessing
- 1 red-team account that never appears in the auth log

The attackers are deliberately easy to find. The fixture tests the code, not the model.
