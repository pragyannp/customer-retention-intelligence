"""An invented small world in the same files and columns as the originals: a telephone company, an airline, a retention campaign and a shop.
The true hazards and effects are known here, so a test can ask whether the models have found them. Nothing comes from the original data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CUSTOMERS, MEMBERS, CALLED, SHOPPERS = 6000, 1500, 3000, 9000


def telephone(folder: Path, rng: np.random.Generator) -> pd.DataFrame:
    n = CUSTOMERS
    months = rng.integers(6, 50, n)
    days = np.where(rng.random(n) < 0.7, months * 30, rng.integers(0, 900, n)).clip(0, months * 30)
    bill, minutes = rng.gamma(4, 15, n), rng.gamma(2, 250, n)
    change = rng.normal(0, 200, n)
    late = (days >= 300) & (days <= 380)
    # the truth: a jump when the contract ends, an old handset, and a drop in minutes that matters only when the bill is high
    eta = -4.2 + 0.9 * np.isin(months, [11, 12]) + 0.7 * late - 0.6 * np.tanh(change / 150) * (bill > 60)
    left = rng.random(n) < 1 / (1 + np.exp(-(eta + 4.1)))
    g = lambda scale, k=2: rng.gamma(k, scale, n)
    ids = 1_000_000 + np.arange(n)
    record = {
        "Customer_ID": ids, "churn": left.astype(int), "months": months, "eqpdays": days, "phones": rng.integers(1, 4, n), "models": 1, "hnd_price": rng.choice([29.99, 99.99, 149.99], n),
        "rev_Mean": bill, "totmrc_Mean": bill * 0.8, "avgrev": bill * rng.uniform(0.8, 1.2, n), "totrev": bill * months, "adjrev": bill * months, "change_rev": rng.normal(0, 10, n),
        "ovrrev_Mean": g(5), "ovrmou_Mean": g(10), "roam_Mean": g(1), "mou_Mean": minutes, "avg3rev": bill, "avg6rev": bill, "totmou": minutes * months, "totcalls": g(500), "avgmou": minutes,
        "avgqty": g(60), "avg3mou": minutes * 1.02, "avg3qty": g(60), "avg6mou": minutes * 1.01, "avg6qty": g(60), "attempt_Mean": g(60), "complete_Mean": g(50), "plcd_vce_Mean": g(55),
        "recv_vce_Mean": g(25), "comp_vce_Mean": g(50), "comp_dat_Mean": g(0.5), "inonemin_Mean": g(12), "threeway_Mean": g(0.2), "callwait_Mean": g(1), "callfwdv_Mean": g(0.01), "da_Mean": g(0.4),
        "opk_vce_Mean": g(30), "peak_vce_Mean": g(40), "mou_peav_Mean": g(90), "mou_opkv_Mean": g(80), "change_mou": change, "owylis_vce_Mean": g(12), "drop_blk_Mean": g(4), "drop_vce_Mean": g(3),
        "blck_vce_Mean": g(2), "unan_vce_Mean": g(13), "custcare_Mean": g(1), "cc_mou_Mean": g(2),
    }  # fmt: skip
    client = {
        "Customer_ID": ids, "uniqsubs": rng.integers(1, 4, n), "actvsubs": 1, "lor": rng.integers(0, 15, n).astype(float), "adults": rng.integers(1, 5, n).astype(float),
        "income": rng.integers(1, 10, n).astype(float), "numbcars": rng.integers(0, 4, n).astype(float), "refurb_new": rng.choice(["N", "R"], n, p=[0.85, 0.15]), "asl_flag": rng.choice(["N", "Y"], n),
        "dualband": rng.choice(["N", "Y"], n), "creditcd": rng.choice(["N", "Y"], n), "new_cell": rng.choice(["U", "Y", "N"], n), "truck": rng.integers(0, 2, n).astype(float), "rv": 0.0,
        "infobase": np.where(rng.random(n) < 0.8, "M", None), "hnd_webcap": rng.choice(["WCMB", "WC"], n), "crclscod": rng.choice(["AA", "A", "BA", "ZZ9"], n, p=[0.5, 0.3, 0.19, 0.01]),
        "area": rng.choice(["NORTH", "SOUTH", "WEST"], n), "prizm_social_one": rng.choice(["S", "U", "T"], n), "ownrent": rng.choice(["O", "R"], n), "dwlltype": rng.choice(["S", "M"], n),
        "HHstatin": rng.choice(["C", "I"], n), "dwllsize": rng.choice(["A", "B"], n), "ethnic": "N", "marital": "U",
    }  # fmt: skip
    record, client = pd.DataFrame(record), pd.DataFrame(client)
    record.loc[:20, "eqpdays"] = -3
    record.loc[rng.random(n) < 0.02, ["change_mou", "avg6mou"]] = np.nan
    client.loc[rng.random(n) < 0.3, ["income", "numbcars"]] = np.nan
    folder.mkdir(parents=True, exist_ok=True)
    record.to_csv(folder / "Record.csv", index=False)
    client.sample(frac=1, random_state=1).to_csv(folder / "Client.csv", index=False)
    return pd.DataFrame({"id": ids, "eta": eta, "left": left})


def airline(folder: Path, rng: np.random.Generator) -> None:
    n = MEMBERS
    joined = rng.integers(-40, 24, n)
    life = np.where(rng.random(n) < 0.12, 8, rng.geometric(0.004, n))
    gone = joined + life
    cancelled = np.where(gone <= 24, gone, np.nan)
    year, month = lambda m: 2017 + (m - 1) // 12, lambda m: (m - 1) % 12 + 1
    promoted = (joined >= 14) & (joined <= 16)
    ids = 100_000 + np.arange(n)
    pd.DataFrame(
        {
            "Loyalty Number": ids, "Province": "Ontario", "Gender": rng.choice(["Male", "Female"], n), "Education": rng.choice(["College", "Bachelor"], n), "Salary": rng.gamma(9, 9000, n),
            "Marital Status": "Single", "Loyalty Card": rng.choice(["Star", "Nova", "Aurora"], n), "CLV": rng.gamma(3, 2500, n), "Enrollment Type": np.where(promoted, "2018 Promotion", "Standard"),
            "Enrollment Year": year(joined), "Enrollment Month": month(joined), "Cancellation Year": pd.array(np.where(np.isnan(cancelled), np.nan, year(np.nan_to_num(cancelled))), "Int64"),
            "Cancellation Month": pd.array(np.where(np.isnan(cancelled), np.nan, month(np.nan_to_num(cancelled))), "Int64"),
        }
    ).to_csv(folder / "Customer Loyalty History.csv", index=False)  # fmt: skip
    habit = rng.beta(6, 4, n)
    rows = []
    for m in range(1, 25):
        here = (joined <= m) & ~(gone <= m)
        flew = np.where(here & (rng.random(n) < habit), rng.poisson(2 + 3 * (promoted & (m - joined <= 6)), n) + 1, 0)
        rows.append(pd.DataFrame({"Loyalty Number": ids, "Year": year(m), "Month": month(m), "Total Flights": flew, "Distance": flew * 900, "Points Accumulated": flew * 90, "Points Redeemed": 0}))
    pd.concat(rows).to_csv(folder / "Customer Flight Activity.csv", index=False)


def campaign(folder: Path, rng: np.random.Generator) -> None:
    n = CALLED
    x = rng.normal(0, 1, (n, 160)) * np.linspace(4, 0.5, 160)
    t = rng.random(n) < 0.75
    y = rng.random(n) < 0.06 * np.where(t, 0.7, 1.0) * np.exp(0.15 * x[:, 0])
    d = pd.DataFrame(x, columns=[f"PC{i}" for i in range(1, 161)])
    d["FACTOR1"], d["FACTOR2"] = rng.choice(["a", "b", "c"], n), rng.choice(["x", "y"], n)
    d.assign(t=t.astype(int), y=y.astype(int)).to_parquet(folder / "churn-uplift.pq")


def shop(folder: Path, rng: np.random.Generator) -> None:
    n = SHOPPERS
    womens, mens = rng.integers(0, 2, n), rng.integers(0, 2, n)
    mail = rng.choice(["No E-Mail", "Mens E-Mail", "Womens E-Mail"], n)
    recency = rng.integers(1, 13, n)
    p = 0.16 - 0.006 * recency + 0.12 * ((mail == "Womens E-Mail") & (womens == 1)) + 0.07 * (mail == "Mens E-Mail")  # the women's e-mail helps only those who buy women's clothes
    visit = rng.random(n) < p
    bought = visit & (rng.random(n) < 0.1)
    pd.DataFrame(
        {
            "recency": recency, "history_segment": "x", "history": rng.gamma(1.5, 160, n) + 30, "mens": mens, "womens": womens, "zip_code": rng.choice(["Rural", "Urban", "Surburban"], n),
            "newbie": rng.integers(0, 2, n), "channel": rng.choice(["Web", "Phone", "Multichannel"], n), "segment": mail, "visit": visit.astype(int), "conversion": bought.astype(int), "spend": np.where(bought, 100.0, 0),
        }
    ).to_csv(folder / "h.csv", index=False)  # fmt: skip


def write(folder: Path, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    truth = telephone(folder, rng)
    airline(folder, rng), campaign(folder, rng), shop(folder, rng)
    return truth
