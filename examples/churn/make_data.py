"""Create churn.csv: a made-up customer table with problems planted on purpose."""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 3000

tenure = rng.gamma(2.0, 14.0, n).round().clip(1, 72)
monthly_fee = rng.normal(65, 22, n).clip(15, 140).round(2)
support_calls = rng.poisson(1.4, n)
contract = rng.choice(["monthly", "yearly", "two-year"], n, p=[0.55, 0.30, 0.15])
region = rng.choice(["north", "south", "east", "west"], n)
last_login_days = rng.exponential(9, n).round()

logit = (
    -3.7
    - 0.035 * tenure
    + 0.014 * monthly_fee
    + 0.42 * support_calls
    + 0.9 * (contract == "monthly")
    + 0.05 * last_login_days
)
churned = rng.random(n) < 1 / (1 + np.exp(-logit))

# Planted problem 1: the closing bill exists only once a customer has already left.
closing_bill = np.where(churned, rng.normal(80, 20, n).clip(5), 0).round(2)

df = pd.DataFrame(
    {
        "customer_id": [f"CUST-{i:05d}" for i in range(n)],
        "tenure_months": tenure.astype(int),
        "monthly_fee": monthly_fee,
        "support_calls": support_calls,
        "contract": contract,
        "region": region,
        "last_login_days": last_login_days.astype(int),
        "closing_bill": closing_bill,
        "churned": np.where(churned, "yes", "no"),
    }
)
# Planted problem 2: an export glitch repeats 6% of the rows.
df = pd.concat([df, df.sample(frac=0.06, random_state=1)]).sample(frac=1, random_state=2)
df.to_csv(Path(__file__).with_name("churn.csv"), index=False)
print(f"{len(df)} rows, {(df.churned == 'yes').mean():.1%} churned")
