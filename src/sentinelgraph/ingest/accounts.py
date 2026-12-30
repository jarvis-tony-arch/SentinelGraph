"""Classify LANL account names.

Security rationale: the red-team labels are human user accounts, while computer
accounts (``C123$``), anonymous logons and built-in service accounts
authenticate automatically and in huge volumes. Classifying every account once,
at ingest, makes each later filtering choice explicit and measurable instead of
an ad-hoc string test scattered through the code.
"""

import re
from collections.abc import Iterable

import pandas as pd

ACCOUNT_TYPES = ("user", "machine", "anonymous", "system", "other")

# Account-filtering policies: which source-account types each one keeps.
# `users_only` is the detection population (docs/DESIGN.md, Phase 2).
POLICIES: dict[str, tuple[str, ...]] = {
    "all_accounts": ACCOUNT_TYPES,
    "exclude_machine_anonymous": ("user", "system", "other"),
    "users_only": ("user",),
}

DEFAULT_USER_PATTERN = r"^U\d+$"
DEFAULT_SYSTEM_ACCOUNTS = ("SYSTEM", "LOCAL SERVICE", "NETWORK SERVICE")


def classify_accounts(
    accounts: pd.Series,
    user_pattern: str = DEFAULT_USER_PATTERN,
    system_accounts: Iterable[str] = DEFAULT_SYSTEM_ACCOUNTS,
) -> pd.Series:
    """Label each ``name@domain`` account as one of :data:`ACCOUNT_TYPES`.

    Rules, checked in this order:

    * ``machine``: name ends with ``$`` (Windows computer account)
    * ``anonymous``: ``ANONYMOUS LOGON``
    * ``system``: a built-in service account such as ``SYSTEM``
    * ``user``: name matches ``user_pattern`` (LANL users look like ``U123``)
    * ``other``: anything else, kept and reported rather than guessed at

    Performance: account names repeat heavily, so each distinct name is
    classified once and the result mapped back (much faster on large chunks).
    """
    codes, uniques = pd.factorize(accounts)
    labels = _classify_unique(pd.Series(uniques, dtype=str), user_pattern, system_accounts)
    result = pd.Categorical.from_codes(
        labels.cat.codes.to_numpy()[codes], dtype=pd.CategoricalDtype(list(ACCOUNT_TYPES))
    )
    return pd.Series(result, index=accounts.index)


def _classify_unique(
    accounts: pd.Series, user_pattern: str, system_accounts: Iterable[str]
) -> pd.Series:
    name = accounts.str.split("@", n=1).str[0]
    upper = name.str.upper()
    system = {s.upper() for s in system_accounts}
    is_user = name.str.fullmatch(re.compile(user_pattern)).fillna(False).astype(bool)

    result = pd.Series("other", index=accounts.index, dtype="object")
    result[is_user] = "user"
    result[upper.isin(system)] = "system"
    result[upper.eq("ANONYMOUS LOGON")] = "anonymous"
    result[name.str.endswith("$")] = "machine"
    return result.astype(pd.CategoricalDtype(list(ACCOUNT_TYPES)))
