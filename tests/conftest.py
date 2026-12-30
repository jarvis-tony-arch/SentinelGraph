import pandas as pd
import pytest

from sentinelgraph.config.settings import AUTH_COLUMNS


def make_events(rows):
    df = pd.DataFrame(rows, columns=AUTH_COLUMNS)
    df["timestamp"] = df["timestamp"].astype("int64")
    return df


@pytest.fixture
def events():
    """A tiny hand-written event log with known properties."""
    rows = [
        (1, "U1@DOM1", "U1@DOM1", "C1", "C2", "Kerberos", "Network", "LogOn", "Success"),
        (5, "U1@DOM1", "U1@DOM1", "C1", "C3", "Kerberos", "Network", "LogOn", "Fail"),
        (9, "U1@DOM1", "U9@DOM1", "C1", "C3", "NTLM", "Interactive", "LogOn", "Success"),
        (2, "U2@DOM1", "U2@DOM1", "C4", "C4", "Negotiate", "Interactive", "LogOn", "Success"),
        (3, "C7$@DOM1", "C7$@DOM1", "C7", "C1", "Kerberos", "Network", "TGS", "Success"),
        (
            4,
            "ANONYMOUS LOGON@C586",
            "ANONYMOUS LOGON@C586",
            "C8",
            "C586",
            "NTLM",
            "Network",
            "LogOn",
            "Success",
        ),
    ]
    return make_events(rows)


def failed_rows(user, count):
    return [(i, user, user, "C1", "C2", "NTLM", "Network", "LogOn", "Fail") for i in range(count)]


@pytest.fixture
def lateral_movement_events():
    """30 ordinary users plus one planted attacker doing lateral movement.

    Ordinary users log on from their own workstation to 1-2 shared servers.
    The attacker hops across 25 hosts with NTLM, a few failures and one
    logon as another account: the pattern Phase 5 graph features target.
    """
    rows = []
    t = 0
    for i in range(30):
        user = f"U{i}@DOM1"
        for j in range(20):
            t += 1
            server = f"S{(i + j) % 2}"
            rows.append((t, user, user, f"W{i}", server, "Kerberos", "Network", "LogOn", "Success"))
    attacker = "ATTACKER@DOM1"
    host = "W99"
    for hop in range(25):
        t += 1
        target = f"H{hop}"
        if hop % 5 == 0:
            rows.append((t, attacker, attacker, host, target, "NTLM", "Network", "LogOn", "Fail"))
        dst_user = "U3@DOM1" if hop == 10 else attacker
        rows.append((t, attacker, dst_user, host, target, "NTLM", "Network", "LogOn", "Success"))
        host = target
    return make_events(rows)


@pytest.fixture
def synthetic_settings(tmp_path):
    """Settings pointing at the synthetic fixture, writing into a temp folder."""
    from sentinelgraph.config.settings import (
        SYNTHETIC_AUTH_FILE,
        SYNTHETIC_REDTEAM_FILE,
        Settings,
    )

    settings = Settings()
    settings.paths.auth_file = SYNTHETIC_AUTH_FILE
    settings.paths.redteam_file = SYNTHETIC_REDTEAM_FILE
    settings.paths.processed_dir = tmp_path / "out"
    return settings
