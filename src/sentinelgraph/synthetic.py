"""Generate a small synthetic dataset in the LANL auth/redteam format.

The real LANL dataset is ~70 GB uncompressed, so this module produces a
lightweight, deterministic stand-in for demos, tests and CI (it is written to
``tests/fixtures/``). It contains:

* ordinary users with stable habits (few machines, mostly successful logons),
* machine accounts (``C123$``) and anonymous logons,
* built-in service accounts (``SYSTEM``...), an unclassified ``svc_backup``
  account, and ``?`` placeholders for unknown values,
* a few noisy-but-benign users (password typos, service misconfiguration),
* red-team accounts performing lateral movement and credential guessing,
  which are written to the red-team ground-truth file.

The data is designed so that the attackers are easy to find. It exercises the
code; it is not a benchmark.

Usage::

    sentinelgraph make-synthetic [--output-dir tests/fixtures] [--seed 7]
"""

import gzip
import io
from operator import itemgetter
from pathlib import Path

import numpy as np

DOMAIN = "DOM1"
DAY = 86_400
DURATION = 3 * DAY
AUTH_TYPES = ["Kerberos", "Negotiate", "NTLM", "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0"]
LOGON_TYPES = ["Network", "Interactive", "Batch", "Service", "Unlock", "RemoteInteractive"]
ORIENTATIONS = ["LogOn", "LogOff", "TGS", "TGT", "AuthMap"]

N_USERS = 300
N_COMPUTERS = 600
SERVERS = [f"C{i}" for i in range(1, 21)]
NOISY_USERS = ["U40", "U77", "U151"]
REDTEAM_USERS = ["U66", "U101", "U212", "U250", "U289"]
REDTEAM_UNOBSERVED = ["U9999"]  # in ground truth but absent from auth sample
LATE_REDTEAM_USER = "U180"  # attacks on day 2 only, so the test split has a positive
# Features the late attacker's behaviour raises (used by the Phase 7 sanity
# check): ~30 NTLM hops to random hosts in a few hours from 03:00, 0-2 failed
# guesses before each hop, moving on to the reached host half the time.
LATE_REDTEAM_SIGNALS = frozenset(
    {
        "total_events",
        "success_events",
        "failed_events",
        "failure_rate",
        "failure_burst_max",
        "burstiness",
        "active_buckets",
        "night_share",
        "off_hours_share",
        "day_type_volume_ratio",
        "first_seen_destinations",
        "first_seen_src_dst_pairs",
        "rare_destinations",
        "unique_destination_computers",
        "unique_source_computers",
        "destination_entropy",
        "ntlm_share",
        "z_total_events",
        "z_unique_destinations",
        "z_failed_events",
        "peer_destination_deviation",
    }
)


def _user(name: str) -> str:
    return f"{name}@{DOMAIN}"


def generate(seed: int = 7) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    rng = np.random.default_rng(seed)
    auth: list[tuple[object, ...]] = []
    redteam: list[tuple[object, ...]] = []

    def event(t: object, *rest: object) -> None:
        # rest = src_user, dst_user, src_computer, dst_computer, auth_type,
        #        logon_type, orientation, status
        auth.append((int(str(t)), *rest))

    # Ordinary and noisy users -------------------------------------------------
    for i in range(1, N_USERS + 1):
        name = f"U{i}"
        user = _user(name)
        workstation = f"C{rng.integers(100, N_COMPUTERS)}"
        servers = list(rng.choice(SERVERS, size=rng.integers(1, 4), replace=False))
        n_events = int(rng.poisson(rng.choice([15, 40, 120])))
        fail_rate = 0.25 if name in NOISY_USERS else 0.01
        preferred_auth = rng.choice(AUTH_TYPES[:2])
        for t in np.sort(rng.integers(0, DURATION, size=max(n_events, 3))):
            dst = workstation if rng.random() < 0.4 else rng.choice(servers)
            event(
                t,
                user,
                user,
                workstation,
                dst,
                preferred_auth if rng.random() < 0.9 else "NTLM",
                "Interactive" if dst == workstation else "Network",
                rng.choice(ORIENTATIONS[:3]),
                "Fail" if rng.random() < fail_rate else "Success",
            )

    # Machine and anonymous accounts --------------------------------------------
    for c in rng.choice(np.arange(100, N_COMPUTERS), size=80, replace=False):
        account = f"C{c}$@{DOMAIN}"
        for t in np.sort(rng.integers(0, DURATION, size=rng.integers(20, 200))):
            event(
                t,
                account,
                account,
                f"C{c}",
                rng.choice(SERVERS),
                "Kerberos",
                "Network",
                rng.choice(["TGS", "TGT"]),
                "Success",
            )
    for t in np.sort(rng.integers(0, DURATION, size=150)):
        event(
            t,
            "ANONYMOUS LOGON@C586",
            "ANONYMOUS LOGON@C586",
            f"C{rng.integers(100, N_COMPUTERS)}",
            "C586",
            "NTLM",
            "Network",
            "LogOn",
            "Success",
        )

    # Red-team activity ----------------------------------------------------------
    for name in REDTEAM_USERS:
        user = _user(name)
        foothold = f"C{rng.integers(100, N_COMPUTERS)}"
        start = int(rng.integers(DAY // 2, 2 * DAY))
        current = foothold
        n_hops = int(rng.integers(25, 60))
        for hop in range(n_hops):
            t = start + hop * int(rng.integers(30, 600))
            target = f"C{rng.integers(21, N_COMPUTERS)}"
            # credential guessing before each successful hop
            for _ in range(int(rng.integers(0, 3))):
                event(t, user, user, current, target, "NTLM", "Network", "LogOn", "Fail")
            # sometimes authenticate as another (harvested) account
            dst_user = user if rng.random() < 0.7 else _user(f"U{rng.integers(1, N_USERS)}")
            event(
                t + 1,
                user,
                dst_user,
                current,
                target,
                rng.choice(["NTLM", "MICROSOFT_AUTHENTICATION_PACKAGE_V1_0"]),
                rng.choice(["Network", "RemoteInteractive", "Service"]),
                "LogOn",
                "Success",
            )
            redteam.append((t + 1, user, current, target))
            if rng.random() < 0.5:
                current = target

    # Service accounts and unknown ("?") values, as seen in LANL --------------
    # A separate random stream keeps every row generated above unchanged.
    extra = np.random.default_rng(seed + 1)
    for account in ("SYSTEM", "LOCAL SERVICE", "NETWORK SERVICE"):
        for t in np.sort(extra.integers(0, DURATION, size=60)):
            host = f"C{extra.integers(100, N_COMPUTERS)}"
            event(
                t,
                f"{account}@{host}",
                f"{account}@{host}",
                host,
                host,
                "Negotiate",
                "Service",
                "LogOn",
                "Success",
            )
    for t in np.sort(extra.integers(0, DURATION, size=120)):
        host = f"C{extra.integers(100, N_COMPUTERS)}"
        event(
            t, f"{host}$@{DOMAIN}", f"{host}$@{DOMAIN}", host, host, "?", "?", "LogOff", "Success"
        )
    for t in np.sort(extra.integers(0, DURATION, size=10)):
        event(
            t,
            "svc_backup@DOM1",
            "svc_backup@DOM1",
            "C300",
            "C2",
            "Kerberos",
            "Batch",
            "LogOn",
            "Success",
        )

    # A late attacker, active only on day 2 (an ordinary user until then).
    user = _user(LATE_REDTEAM_USER)
    current = f"C{extra.integers(100, N_COMPUTERS)}"
    t = 2 * DAY + 3 * 3600
    for _ in range(30):
        t += int(extra.integers(30, 600))
        target = f"C{extra.integers(21, N_COMPUTERS)}"
        for _ in range(int(extra.integers(0, 3))):
            event(t, user, user, current, target, "NTLM", "Network", "LogOn", "Fail")
        event(t + 1, user, user, current, target, "NTLM", "Network", "LogOn", "Success")
        redteam.append((t + 1, user, current, target))
        if extra.random() < 0.5:
            current = target

    for name in REDTEAM_UNOBSERVED:
        redteam.append((DURATION - 10, _user(name), "C1", "C2"))

    auth.sort(key=itemgetter(0))
    redteam.sort(key=itemgetter(0))
    return auth, redteam


def _write_gzip(path: Path, rows: list[tuple[object, ...]]) -> None:
    text = "\n".join(",".join(str(v) for v in row) for row in rows) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    # mtime=0 keeps the output byte-for-byte reproducible.
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as fh:
        fh.write(text.encode())
    path.write_bytes(buffer.getvalue())


def write_synthetic_dataset(output_dir: Path, seed: int = 7) -> tuple[Path, Path, int, int]:
    """Write ``auth_synthetic.txt.gz`` and ``redteam_synthetic.txt.gz``.

    Returns the two paths and the number of auth and red-team events.
    """
    auth, redteam = generate(seed)
    auth_path = Path(output_dir) / "auth_synthetic.txt.gz"
    redteam_path = Path(output_dir) / "redteam_synthetic.txt.gz"
    _write_gzip(auth_path, auth)
    _write_gzip(redteam_path, redteam)
    return auth_path, redteam_path, len(auth), len(redteam)
