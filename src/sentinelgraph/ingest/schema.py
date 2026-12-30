"""Row-level validation of raw LANL records with pandera.

Design choice: rows are read as text first, then validated here. A single bad
value (a non-numeric time, an unknown status) then rejects only its own row,
with a recorded reason, instead of failing a whole block or being silently
coerced to NaN. Rows with the wrong number of fields never reach this module:
the CSV reader rejects them (reason ``field_count``).

Unknown values written as ``?`` are valid: LANL uses them for missing
authentication and logon types, and they are kept as an explicit category.
"""

from dataclasses import dataclass, field

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

_NON_EMPTY = pa.Check.str_length(min_value=1)
_DIGITS = pa.Check.str_matches(r"^\d+$")


def _text(*checks: pa.Check) -> pa.Column:
    return pa.Column(str, checks=[_NON_EMPTY, *checks], nullable=False)


AUTH_RAW_SCHEMA = pa.DataFrameSchema(
    {
        "timestamp": _text(_DIGITS),
        "source_user": _text(),
        "destination_user": _text(),
        "source_computer": _text(),
        "destination_computer": _text(),
        "authentication_type": _text(),
        "logon_type": _text(),
        "authentication_orientation": _text(),
        "status": _text(pa.Check.isin(["Success", "Fail"])),
    },
    strict=True,
    name="lanl_auth_raw",
)

REDTEAM_RAW_SCHEMA = pa.DataFrameSchema(
    {
        "timestamp": _text(_DIGITS),
        "user": _text(),
        "source_computer": _text(),
        "destination_computer": _text(),
    },
    strict=True,
    name="lanl_redteam_raw",
)


@dataclass
class ValidationResult:
    """Valid rows plus a count of rejected rows per reason."""

    valid: pd.DataFrame
    rejected: pd.DataFrame
    reasons: dict[str, int] = field(default_factory=dict)


def validate_raw(df: pd.DataFrame, schema: pa.DataFrameSchema) -> ValidationResult:
    """Split ``df`` into valid and rejected rows.

    Each rejected row is counted once, under the first column that failed
    (e.g. ``timestamp`` or ``status``). ``rejected`` carries a ``reason``
    column so samples can be written for inspection.
    """
    try:
        schema.validate(df, lazy=True)
    except SchemaErrors as exc:
        cases = exc.failure_cases
        cases = cases[cases["index"].notna()]
        if cases.empty:  # a schema-level error (e.g. missing column), not a row error
            raise
        order = {name: i for i, name in enumerate(df.columns)}
        cases = cases.assign(_order=cases["column"].map(order)).sort_values("_order")
        first = cases.drop_duplicates("index").set_index("index")["column"]
        bad = df.index.isin(first.index)
        rejected = df[bad].assign(reason=first.reindex(df.index[bad]).to_numpy())
        reasons = {str(k): int(v) for k, v in rejected["reason"].value_counts().items()}
        return ValidationResult(df[~bad], rejected, reasons)
    return ValidationResult(df, df.iloc[0:0].assign(reason=pd.Series(dtype=str)), {})
