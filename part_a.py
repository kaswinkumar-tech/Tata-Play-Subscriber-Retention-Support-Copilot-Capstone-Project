import os
from re import sub
import sqlite3
import pandas as pd
import numpy as np

# Create folders if they don't exist
os.makedirs("data/clean", exist_ok=True)
os.makedirs("sql", exist_ok=True)

# 1. Read the raw CSV files
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

# 2. Clean subscribers tables
print("Subscribers raw rows:", len(subscribers))
print("Subscribers duplicates:", subscribers.duplicated().sum())
print("Recharges raw rows:", len(recharges))
print("Recharges duplicates:", recharges.duplicated().sum())

# clean subscribers (leave missing values as NaN!)
subscribers = subscribers.drop_duplicates().copy()

# Clean city names
city_map = {
    "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
    "bombay": "Mumbai", "mumbai": "Mumbai",
    "madras": "Chennai", "chennai": "Chennai",
    "calcutta": "Kolkata", "kolkata": "Kolkata",
    "new delhi": "Delhi", "delhi": "Delhi",
    "hyd": "Hyderabad", "hyderabad": "Hyderabad",
    "pune": "Pune"
}
subscribers["city"] = subscribers["city"].astype(str).str.strip().str.lower().map(city_map)

def clean_auto_renew(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip().lower()
    if s in ["yes", "y", "true", "1"]:
        return "Yes"
    if s in ["no", "n", "false", "0"]:
        return "No"
    return np.nan

subscribers["auto_renew"] = subscribers["auto_renew"].apply(clean_auto_renew)

subscribers["age"] = pd.to_numeric(subscribers["age"], errors="coerce")
subscribers.loc[(subscribers["age"] < 10) | (subscribers["age"] > 100), "age"] = np.nan

subscribers["payment_mode"] = subscribers["payment_mode"].replace(r"^\s*$", np.nan, regex=True)
subscribers.loc[subscribers["payment_mode"].notna(), "payment_mode"] = subscribers.loc[subscribers["payment_mode"].notna(), "payment_mode"].str.strip()

# 3. Clean recharges
recharges = recharges.drop_duplicates().copy()
recharges = recharges[recharges["subscriber_id"].isin(subscribers["subscriber_id"])].copy()
recharges["status"] = recharges["status"].astype(str).str.strip().str.lower()

amt_num = pd.to_numeric(recharges["amount_inr"], errors="coerce")
rebuilt_mask = amt_num.isna()
recharges = recharges.merge(subscribers[["subscriber_id", "monthly_recharge_inr"]], on="subscriber_id", how="left")
recharges["amount_inr"] = np.where(rebuilt_mask, recharges["monthly_recharge_inr"], amt_num)
recharges.drop(columns=["monthly_recharge_inr"], inplace=True)

recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], format="mixed").dt.strftime("%Y-%m-%d")

# 4. Save clean CSVs
subscribers.to_csv("data/clean/subscribers.csv", index=False)
recharges.to_csv("data/clean/recharges.csv", index=False)
plans.to_csv("data/clean/plans.csv", index=False)

# 5. Load clean tables into SQLite database (data/tataplay.db)
conn = sqlite3.connect("data/tataplay.db")
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)
conn.close()

print(f"Clean subscribers: {len(subscribers)} rows | Missing age: {subscribers['age'].isna().sum()} | Missing payment_mode: {subscribers['payment_mode'].isna().sum()}")
print(f"Clean recharges: {len(recharges)} rows | Rebuilt amounts: {rebuilt_mask.sum()} | Success INR: {int(recharges.loc[recharges['status']=='success', 'amount_inr'].sum())}")
print("Saved data/clean/*.csv and data/tataplay.db!")
