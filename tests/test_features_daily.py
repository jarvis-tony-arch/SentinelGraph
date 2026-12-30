"""User-day features checked against a slow, independent pandas reference."""

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pytest

from sentinelgraph.config.settings import SYNTHETIC_AUTH_FILE, FeaturesConfig
from sentinelgraph.features.daily import (
    FEATURE_COLUMNS,
    FEATURE_FAMILIES,
    build_user_day_features,
)
from sentinelgraph.ingest.accounts import POLICIES
from sentinelgraph.ingest.chunked import ingest_auth
from sentinelgraph.ingest.dataset import auth_dataset

CFG = FeaturesConfig()


@pytest.fixture(scope="module")
def ingested(tmp_path_factory):
    out = tmp_path_factory.mktemp("parquet")
    ingest_auth(SYNTHETIC_AUTH_FILE, out)
    return out


@pytest.fixture(scope="module")
def events(ingested):
    keep = ds.field("source_account_type").isin(list(POLICIES["users_only"]))
    return auth_dataset(ingested).to_table(filter=keep).to_pandas()


def _entropy(counts: pd.Series) -> float:
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def reference_features(events: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Each feature straight from its definition, one user-day at a time."""
    ev = events.copy()
    ev["day"] = ev["day"].astype(int)
    ev["hour"] = (ev["timestamp"] % 86400) // 3600
    ev["bucket"] = (ev["timestamp"] - ev["day"] * 86400) // cfg.bucket_seconds
    ev["failed"] = ev["status"] == "Fail"
    rows = []
    for (day, user), g in ev.groupby(["day", "source_user"], sort=True):
        past = ev[ev["day"] < day]
        mine = past[past["source_user"] == user]
        total = len(g)
        row = {"day": day, "user": user, "total_events": total}
        row["success_events"] = int((g["status"] == "Success").sum())
        row["failed_events"] = int(g["failed"].sum())
        row["failure_rate"] = row["failed_events"] * 100 / total
        row["cross_user_events"] = int((g["source_user"] != g["destination_user"]).sum())
        fails = g[g["failed"]].groupby("bucket").size()
        row["failure_burst_max"] = int(fails.max()) if len(fails) else 0
        row["active_time_span"] = int(g["timestamp"].max() - g["timestamp"].min())
        buckets = g.groupby("bucket").size()
        row["active_buckets"] = len(buckets)
        row["burstiness"] = buckets.max() * len(buckets) / total

        hist = mine.groupby("hour").size()
        if len(hist):
            share = g["hour"].map(hist).fillna(0) / hist.sum()
            row["off_hours_share"] = float((share < cfg.off_hours_min_share).mean())
        else:
            row["off_hours_share"] = 0.0
        if len(past):
            counts = past.groupby("hour").size().reindex(range(24), fill_value=0)
            night = np.argsort(counts.to_numpy(), kind="stable")[: cfg.night_hours]
            row["night_share"] = float(g["hour"].isin(night).mean())
        else:
            row["night_share"] = 0.0
        weekend = (day % 7) in cfg.weekend_days
        same_type = mine[mine["day"].mod(7).isin(cfg.weekend_days) == weekend]
        per_day = same_type.groupby("day").size()
        row["day_type_volume_ratio"] = total / per_day.mean() if len(per_day) else 1.0

        dsts, srcs = set(g["destination_computer"]), set(g["source_computer"])
        row["first_seen_destinations"] = len(dsts - set(mine["destination_computer"]))
        row["first_seen_auth_types"] = len(
            set(g["authentication_type"]) - set(mine["authentication_type"])
        )
        pairs = set(zip(g["source_computer"], g["destination_computer"], strict=True))
        old_pairs = set(zip(mine["source_computer"], mine["destination_computer"], strict=True))
        row["first_seen_src_dst_pairs"] = len(pairs - old_pairs)
        users_per_host = past.groupby("destination_computer")["source_user"].nunique()
        row["rare_destinations"] = sum(
            users_per_host.get(h, 0) <= cfg.rare_host_max_users for h in dsts
        )

        row["unique_destination_computers"] = len(dsts)
        row["unique_source_computers"] = len(srcs)
        row["unique_authentication_types"] = g["authentication_type"].nunique()
        row["unique_logon_types"] = g["logon_type"].nunique()
        row["destination_entropy"] = _entropy(g.groupby("destination_computer").size())
        ntlm = (g["authentication_type"] == "NTLM").sum()
        kerberos = (g["authentication_type"] == "Kerberos").sum()
        row["ntlm_share"] = ntlm / (ntlm + kerberos) if ntlm + kerberos else 0.0

        mine_days = mine.groupby("day").agg(
            total_events=("timestamp", "size"),
            unique_destination_computers=("destination_computer", "nunique"),
            failed_events=("failed", "sum"),
        )
        for z_name, base in [
            ("z_total_events", "total_events"),
            ("z_unique_destinations", "unique_destination_computers"),
            ("z_failed_events", "failed_events"),
        ]:
            values = mine_days[base].astype(float)
            if len(values) >= 2:
                std = max(values.std(ddof=1), cfg.z_std_floor)
                row[z_name] = (row[base] - values.mean()) / std
            else:
                row[z_name] = 0.0
        top = mine.groupby("destination_computer").size()
        if len(top):
            best = top[top == top.max()].index.min()  # ties: first host name
            row["peer"] = best
        else:
            row["peer"] = None
        rows.append(row)
    ref = pd.DataFrame(rows)
    ref["peer"] = ref["peer"].fillna("<none>")
    grouped = ref.groupby(["day", "peer"])["unique_destination_computers"]
    median = grouped.transform("median")
    mad = (
        (ref["unique_destination_computers"] - median)
        .abs()
        .groupby([ref["day"], ref["peer"]])
        .transform("median")
    )
    ref["peer_destination_deviation"] = (ref["unique_destination_computers"] - median) / (
        1.4826 * mad + 1
    )
    return ref[["day", "user", *FEATURE_COLUMNS]]


def test_every_feature_matches_the_reference(ingested, events):
    built = build_user_day_features(ingested, 0, 2)
    ref = reference_features(events, CFG)
    assert list(built.columns) == ["day", "user", *FEATURE_COLUMNS]
    built = built.sort_values(["day", "user"], ignore_index=True)
    ref = ref.sort_values(["day", "user"], ignore_index=True)
    assert len(built) == len(ref)
    assert (built["user"] == ref["user"]).all()
    for col in FEATURE_COLUMNS:
        np.testing.assert_allclose(
            built[col].to_numpy(float), ref[col].to_numpy(float), rtol=1e-9, atol=1e-9, err_msg=col
        )


def test_small_batches_give_the_same_features(ingested):
    whole = build_user_day_features(ingested, 0, 2)
    pieces = build_user_day_features(ingested, 0, 2, batch_rows=1_000)
    pd.testing.assert_frame_equal(whole, pieces)


def test_history_features_are_neutral_on_the_first_day(ingested):
    day0 = build_user_day_features(ingested, 0, 0)
    for col in ["off_hours_share", "night_share", "z_total_events", "z_failed_events"]:
        assert (day0[col] == 0).all(), col
    assert (day0["day_type_volume_ratio"] == 1).all()
    assert (day0["first_seen_src_dst_pairs"] > 0).all()


def test_feature_settings_change_the_features(ingested):
    default = build_user_day_features(ingested, 0, 2)
    wider = build_user_day_features(
        ingested, 0, 2, cfg=FeaturesConfig(bucket_seconds=3600, rare_host_max_users=100)
    )
    assert (wider["burstiness"] != default["burstiness"]).any()
    assert (wider["rare_destinations"] >= default["rare_destinations"]).all()


def test_families_cover_each_column_once():
    columns = [c for cols in FEATURE_FAMILIES.values() for c in cols]
    assert len(columns) == len(set(columns)) == len(FEATURE_COLUMNS)


@pytest.mark.parametrize(
    "kwargs",
    [{"weekend_days": [7]}, {"bucket_seconds": 60}, {"night_hours": 24}],
)
def test_feature_config_is_validated(kwargs):
    with pytest.raises(ValueError):
        FeaturesConfig(**kwargs)
