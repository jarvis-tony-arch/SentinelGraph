import pandas as pd
import pytest

from src.config.settings import AUTH_COLUMNS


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
