"""Point-in-time selector that rejects unknown availability instead of using collection dates."""

import pandas as pd


def select_as_of(observations, as_of):
    cutoff = pd.Timestamp(as_of)
    if cutoff.tzinfo is None:
        raise ValueError("as_of must include a timezone.")
    times = pd.to_datetime(observations["available_at"], utc=True, errors="coerce")
    known = observations.loc[times.notna() & times.le(cutoff)]
    for _, group in known.groupby("logical_key", sort=False):
        latest_time = times.loc[group.index].max()
        latest = group.loc[times.loc[group.index].eq(latest_time)]
        if latest.quality_flags.str.contains("conflicting_values", regex=False).any():
            raise ValueError("Conflicting observations at the latest known availability timestamp.")
    mask = times.notna() & times.le(cutoff) & ~observations["quarantined"] & observations["value_vnd"].notna()
    eligible = observations.loc[mask].copy()
    if eligible.empty:
        raise ValueError("No observations with proven available_at <= as_of; collected_at is not a substitute.")
    eligible["_available"] = times.loc[mask]
    chosen = []
    for _, group in eligible.groupby("logical_key", sort=True):
        latest = group.loc[group._available.eq(group._available.max())]
        if latest.value_vnd.astype(str).nunique(dropna=False) > 1:
            raise ValueError("Conflicting observations at the same availability timestamp.")
        chosen.append(latest.sort_values("observation_id").iloc[0])
    return pd.DataFrame(chosen).drop(columns="_available").reset_index(drop=True)
