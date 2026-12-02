import pandas as pd

df = pd.read_csv("data/raw/creditcard.csv")
fraud = df["Class"] == 1
print(f"Rows: {len(df):,}")
print(f"Fraud: {fraud.sum():,} of {len(df):,} ({fraud.mean():.3%})")
print("Always saying legitimate catches no fraud.")
print()
print("Amount, legitimate (0) vs fraud (1):")
print(df.groupby("Class")["Amount"].agg(["count", "median", "mean", "max"]).round(2))
print()
day1 = df["Time"] < 86400
print(f"Span: {df['Time'].max() / 3600:.1f} hours")
print(f"First 24 hours: {day1.sum():,} rows, {df.loc[day1, 'Class'].sum()} fraud")
print(f"After that:     {(~day1).sum():,} rows, {df.loc[~day1, 'Class'].sum()} fraud")