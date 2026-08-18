# Fix required in src/models/recommend.py

Replace the entire `generate_recommendations` function with this corrected version:

```python
def generate_recommendations(
    anomalies_df: pd.DataFrame,
    profile: pd.Series,
    peak_hours: list[int],
    offpeak_hours: list[int],
) -> list[Recommendation]:
    """Only generate a recommendation when actual usage is genuinely
    ABOVE the household's typical baseline for that hour (excess_kw > 0).

    Bug history: earlier versions filtered on the anomaly's residual
    (actual - predicted) being positive instead. That's a DIFFERENT
    condition from excess_kw > 0 (actual - typical) -- it's possible for
    actual to exceed the model's specific prediction for that point while
    still being below the hour's typical/average consumption (e.g. the
    model correctly anticipated an unusually quiet period, and actual
    came in slightly above that low forecast but still below average).
    In that case the OLD logic generated a recommendation telling the
    household to "reduce" usage that was never actually above normal --
    a real, user-facing correctness bug caught by recommend_eval.py
    (which found roughly half of recommendations had negative excess_kw
    on a test run). Filtering on excess_kw directly fixes this at the root.
    """
    recommendations = []

    flagged = anomalies_df[anomalies_df["is_anomaly"]]
    for ts, row in flagged.iterrows():
        hour = ts.hour
        if hour not in peak_hours:
            continue

        typical_kw = float(profile.loc[hour])
        excess_kw = float(row["actual"]) - typical_kw
        if excess_kw <= 0:
            continue

        offpeak_hour = _nearest_offpeak_hour(hour, offpeak_hours)
        typical_offpeak_kw = float(profile.loc[offpeak_hour])

        message = (
            f"Unusually high usage detected at {hour}:00 "
            f"({row['actual']:.2f} kW vs typical {typical_kw:.2f} kW for this hour). "
            f"This is one of your peak hours. Shifting flexible load "
            f"(e.g. laundry, dishwasher) to around {offpeak_hour}:00 "
            f"(your typical usage there is {typical_offpeak_kw:.2f} kW) "
            f"could reduce peak-hour strain."
        )

        recommendations.append(
            Recommendation(
                timestamp=ts,
                hour=hour,
                actual_kw=float(row["actual"]),
                typical_kw=typical_kw,
                excess_kw=excess_kw,
                suggested_offpeak_hour=offpeak_hour,
                message=message,
            )
        )

    return recommendations
```

**What changed**: removed the `if row.get("residual", ...) <= 0: continue` check entirely.
The `excess_kw <= 0: continue` check (which already existed further down) is now the
ONLY filter condition for "is this usage actually above typical" -- computed and checked
immediately after `typical_kw`, before generating the message, instead of relying on a
separate (and inconsistent) residual-based check earlier in the function.

Add the two test functions from `tests/test_recommend_bugfix.py` (in this delta package)
into your existing `tests/test_recommend.py`.
