import pandas as pd
import os

script_dir = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(os.path.join(script_dir, "time_series_covid19_confirmed_global.csv"))

# Drop Province/State, Lat, Long
df = df.drop(columns=["Province/State", "Lat", "Long"])

# Sum all provinces into one row per country
df = df.groupby("Country/Region").sum().reset_index()

print(f"Countries: {df.shape[0]}")
print(f"\nExample — Australia (should be one row now):")
print(df[df["Country/Region"] == "Australia"].iloc[:, :6])

output_path = os.path.join(script_dir, "jhu_aggregated.csv")
df.to_csv(output_path, index=False)
print(f"\nSaved to {output_path}")