"""
Generate SAMPLE IT helpdesk ticket data for portfolio demonstration.

This is NOT real company data. It is synthetic data created with a fixed
random seed so anyone can reproduce the exact same CSV.
Run:  python generate_sample_data.py
Output: data/helpdesk_tickets_sample.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
N_TICKETS = 2400
rng = np.random.default_rng(SEED)

CATEGORIES = ["Hardware", "Software", "Network", "Access & Passwords", "Email", "Printer", "Other"]
CATEGORY_P = [0.22, 0.24, 0.16, 0.18, 0.09, 0.07, 0.04]
# Typical resolution effort multiplier per category (sample assumption)
CATEGORY_EFFORT = {"Hardware": 1.6, "Software": 1.2, "Network": 1.8,
                   "Access & Passwords": 0.5, "Email": 0.8, "Printer": 1.1, "Other": 1.0}
PRIORITIES = ["Critical", "High", "Medium", "Low"]
PRIORITY_P = [0.06, 0.24, 0.45, 0.25]
SLA_TARGET = {"Critical": 4, "High": 8, "Medium": 24, "Low": 48}  # hours
# Median resolution hours by priority before category multiplier
PRIORITY_MEDIAN = {"Critical": 2.5, "High": 6.0, "Medium": 14.0, "Low": 30.0}
DEPARTMENTS = ["Sales", "Finance", "HR", "Operations", "Marketing", "IT", "Customer Support"]
DEPT_P = [0.22, 0.16, 0.10, 0.20, 0.10, 0.07, 0.15]
CHANNELS = ["Email", "Phone", "Portal", "Walk-in"]
CHANNEL_P = [0.38, 0.22, 0.32, 0.08]


def main():
    # Dates across 12 months of 2025, slightly busier mid-year (sample pattern)
    start = pd.Timestamp("2025-01-01")
    day_offsets = rng.integers(0, 365, N_TICKETS)
    created = start + pd.to_timedelta(day_offsets, unit="D") + pd.to_timedelta(
        rng.integers(8, 18, N_TICKETS), unit="h") + pd.to_timedelta(rng.integers(0, 60, N_TICKETS), unit="m")
    created = pd.Series(created).sort_values().reset_index(drop=True)

    category = rng.choice(CATEGORIES, N_TICKETS, p=CATEGORY_P)
    priority = rng.choice(PRIORITIES, N_TICKETS, p=PRIORITY_P)
    department = rng.choice(DEPARTMENTS, N_TICKETS, p=DEPT_P)
    channel = rng.choice(CHANNELS, N_TICKETS, p=CHANNEL_P)

    sla_target = np.array([SLA_TARGET[p] for p in priority], dtype=float)
    median = np.array([PRIORITY_MEDIAN[p] * CATEGORY_EFFORT[c] for p, c in zip(priority, category)])
    # Log-normal resolution times: most tickets fast, a long tail of slow ones
    resolution = rng.lognormal(mean=np.log(median), sigma=0.75)
    resolution = np.round(np.clip(resolution, 0.2, 240), 1)

    # Status: recent tickets more likely still open
    age_days = (pd.Timestamp("2025-12-31") - created).dt.days.to_numpy()
    p_open = np.where(age_days < 14, 0.35, np.where(age_days < 45, 0.10, 0.02))
    u = rng.random(N_TICKETS)
    status = np.where(u < p_open, rng.choice(["Open", "In Progress"], N_TICKETS),
                      rng.choice(["Resolved", "Closed"], N_TICKETS, p=[0.35, 0.65]))
    is_done = np.isin(status, ["Resolved", "Closed"])

    resolved_date = created + pd.to_timedelta(np.where(is_done, resolution, np.nan), unit="h")
    sla_met = np.where(is_done, resolution <= sla_target, np.nan)

    # Satisfaction (1-5) only for completed tickets; higher when SLA met / fast
    base = np.where(sla_met == 1, 4.3, 3.1)
    satisfaction = np.clip(np.round(rng.normal(base, 0.8)), 1, 5)
    satisfaction = np.where(is_done & (rng.random(N_TICKETS) < 0.72), satisfaction, np.nan)

    df = pd.DataFrame({
        "ticket_id": [f"TKT-{i:04d}" for i in range(1, N_TICKETS + 1)],
        "created_date": created.dt.strftime("%Y-%m-%d %H:%M"),
        "resolved_date": pd.Series(resolved_date).dt.strftime("%Y-%m-%d %H:%M"),
        "category": category,
        "priority": priority,
        "status": status,
        "department": department,
        "channel": channel,
        "resolution_hours": np.where(is_done, resolution, np.nan),
        "sla_target_hours": sla_target.astype(int),
        "sla_met": pd.array([True if v == 1 else False if v == 0 else pd.NA for v in sla_met], dtype="boolean"),
        "satisfaction_rating": satisfaction,
    })
    out = Path(__file__).parent / "data" / "helpdesk_tickets_sample.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} SAMPLE tickets -> {out}")


if __name__ == "__main__":
    main()
