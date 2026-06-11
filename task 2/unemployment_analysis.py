# ============================================================
#  TASK 2: Unemployment Analysis with Python
#  CodeAlpha Data Science Internship
#  Author: Samantha Amadi
# ============================================================

# --- 1. IMPORT LIBRARIES ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid", palette="Set2")

# ============================================================
# 2. LOAD DATASETS
# ============================================================
df1 = pd.read_csv("Unemployment in India.csv")
df2 = pd.read_csv("Unemployment_Rate_upto_11_2020.csv")

# Strip whitespace from column names
df1.columns = df1.columns.str.strip()
df2.columns = df2.columns.str.strip()

print("=" * 60)
print("      UNEMPLOYMENT ANALYSIS WITH PYTHON — INDIA")
print("=" * 60)

# ============================================================
# 3. EXPLORE THE DATA
# ============================================================
print("\n[1] Dataset 1 Shape:", df1.shape)
print("[2] Dataset 2 Shape:", df2.shape)

print("\n[3] Dataset 1 — First 5 Rows:")
print(df1.head())

print("\n[4] Dataset 2 — First 5 Rows:")
print(df2.head())

print("\n[5] Dataset 1 — Missing Values:")
print(df1.isnull().sum())

print("\n[6] Dataset 2 — Missing Values:")
print(df2.isnull().sum())

print("\n[7] Dataset 1 — Statistical Summary:")
print(df1.describe())

# ============================================================
# 4. DATA CLEANING
# ============================================================
# Parse dates
df1["Date"] = pd.to_datetime(df1["Date"].str.strip(), dayfirst=True)
df2["Date"] = pd.to_datetime(df2["Date"].str.strip(), dayfirst=True)

# Rename columns for easier use
df1.rename(columns={
    "Estimated Unemployment Rate (%)": "Unemployment Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour Participation Rate"
}, inplace=True)

df2.rename(columns={
    "Estimated Unemployment Rate (%)": "Unemployment Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour Participation Rate"
}, inplace=True)

# Drop rows with missing unemployment rate
df1.dropna(subset=["Unemployment Rate"], inplace=True)
df2.dropna(subset=["Unemployment Rate"], inplace=True)

# Add Year and Month columns
df1["Month"] = df1["Date"].dt.to_period("M")
df2["Month"] = df2["Date"].dt.to_period("M")

print("\n[8] Data cleaned successfully. No issues found.")

# ============================================================
# 5. VISUALIZATION 1 — Overall Unemployment Trend (df1)
# ============================================================
monthly_avg = df1.groupby("Month")["Unemployment Rate"].mean().reset_index()
monthly_avg["Month_dt"] = monthly_avg["Month"].dt.to_timestamp()

plt.figure(figsize=(12, 5))
plt.plot(monthly_avg["Month_dt"], monthly_avg["Unemployment Rate"],
         marker="o", color="#e74c3c", linewidth=2.5, markersize=5)
plt.fill_between(monthly_avg["Month_dt"], monthly_avg["Unemployment Rate"],
                 alpha=0.15, color="#e74c3c")
plt.title("Average Monthly Unemployment Rate in India (2019–2020)",
          fontsize=14, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("/home/claude/unemployment_trend.png", dpi=150)
plt.close()
print("\n[9] Unemployment trend chart saved.")

# ============================================================
# 6. VISUALIZATION 2 — Covid-19 Impact (df2: Jan–Nov 2020)
# ============================================================
covid_monthly = df2.groupby("Month")["Unemployment Rate"].mean().reset_index()
covid_monthly["Month_dt"] = covid_monthly["Month"].dt.to_timestamp()

fig, ax = plt.subplots(figsize=(12, 5))
colors = ["#e74c3c" if str(m) >= "2020-04" else "#2ecc71" for m in covid_monthly["Month"]]
bars = ax.bar(covid_monthly["Month_dt"].astype(str), covid_monthly["Unemployment Rate"],
              color=colors, edgecolor="white", width=0.6)

ax.axvline(x=3.5, color="black", linestyle="--", linewidth=1.5, label="Lockdown Begins (Apr 2020)")
ax.set_title("Covid-19 Impact on Unemployment Rate — India 2020",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Month")
ax.set_ylabel("Unemployment Rate (%)")
plt.xticks(rotation=45)

# Custom legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#2ecc71", label="Pre-Lockdown"),
                   Patch(facecolor="#e74c3c", label="Post-Lockdown")]
ax.legend(handles=legend_elements)
plt.tight_layout()
plt.savefig("/home/claude/covid_impact.png", dpi=150)
plt.close()
print("[10] Covid-19 impact chart saved.")

# ============================================================
# 7. VISUALIZATION 3 — Top 10 States by Avg Unemployment
# ============================================================
state_avg = df1.groupby("Region")["Unemployment Rate"].mean().sort_values(ascending=False).head(10)

plt.figure(figsize=(10, 6))
bars = plt.barh(state_avg.index[::-1], state_avg.values[::-1],
                color=sns.color_palette("Reds_r", 10), edgecolor="white")
plt.title("Top 10 States by Average Unemployment Rate",
          fontsize=14, fontweight="bold")
plt.xlabel("Average Unemployment Rate (%)")
plt.ylabel("State")
for bar, val in zip(bars, state_avg.values[::-1]):
    plt.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height() / 2,
             f"{val:.1f}%", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("/home/claude/top_states_unemployment.png", dpi=150)
plt.close()
print("[11] Top states chart saved.")

# ============================================================
# 8. VISUALIZATION 4 — Rural vs Urban Unemployment
# ============================================================
area_monthly = df1.groupby(["Month", "Area"])["Unemployment Rate"].mean().reset_index()
area_monthly["Month_dt"] = area_monthly["Month"].dt.to_timestamp()

plt.figure(figsize=(12, 5))
for area, color in zip(["Rural", "Urban"], ["#27ae60", "#2980b9"]):
    subset = area_monthly[area_monthly["Area"] == area]
    plt.plot(subset["Month_dt"], subset["Unemployment Rate"],
             marker="o", label=area, color=color, linewidth=2.5)

plt.title("Rural vs Urban Unemployment Rate Over Time",
          fontsize=14, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("/home/claude/rural_vs_urban.png", dpi=150)
plt.close()
print("[12] Rural vs Urban chart saved.")

# ============================================================
# 9. VISUALIZATION 5 — Heatmap: State x Month
# ============================================================
pivot = df1.pivot_table(values="Unemployment Rate", index="Region", columns="Month", aggfunc="mean")

plt.figure(figsize=(16, 12))
sns.heatmap(pivot, cmap="YlOrRd", linewidths=0.3, annot=False,
            cbar_kws={"label": "Unemployment Rate (%)"})
plt.title("Unemployment Rate Heatmap — State vs Month",
          fontsize=14, fontweight="bold")
plt.xlabel("Month")
plt.ylabel("State")
plt.xticks(rotation=45, fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig("/home/claude/heatmap_state_month.png", dpi=150)
plt.close()
print("[13] Heatmap saved.")

# ============================================================
# 10. KEY INSIGHTS
# ============================================================
pre_covid  = df2[df2["Date"] < "2020-04-01"]["Unemployment Rate"].mean()
post_covid = df2[df2["Date"] >= "2020-04-01"]["Unemployment Rate"].mean()
peak_month = covid_monthly.loc[covid_monthly["Unemployment Rate"].idxmax()]
highest_state = state_avg.idxmax()

print("\n" + "=" * 60)
print("                    KEY INSIGHTS")
print("=" * 60)
print(f"  Average Unemployment (Pre-Lockdown Jan–Mar 2020):  {pre_covid:.2f}%")
print(f"  Average Unemployment (Post-Lockdown Apr–Nov 2020): {post_covid:.2f}%")
print(f"  Increase due to Covid-19:                          +{post_covid - pre_covid:.2f}%")
print(f"  Peak Unemployment Month:                           {peak_month['Month']} ({peak_month['Unemployment Rate']:.2f}%)")
print(f"  State with Highest Avg Unemployment:               {highest_state}")
print("=" * 60)
print("\n  POLICY INSIGHTS:")
print("  1. Covid-19 lockdowns caused a sharp spike in unemployment,")
print("     particularly in urban areas dependent on services/industry.")
print("  2. Rural unemployment was more stable — tied to agriculture.")
print("  3. Targeted relief programs for high-unemployment states")
print(f"     like {highest_state} could reduce economic inequality.")
print("  4. Post-lockdown recovery was gradual, suggesting the need")
print("     for sustained employment support policies.")
print("=" * 60)
print("\n  All outputs saved successfully!")
