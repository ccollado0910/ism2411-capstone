"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Christian Collado
Date:   December 2026

Dataset: data/capstone_finance.csv — one row per small-business loan at a
Florida community bank (5,000 rows, 11 columns).

Business Questions:
  1. How does the default rate change as credit scores fall?
  2. Which industries make the bank money, and which ones lose it?
  3. Do riskier borrowers pay enough extra interest to cover the losses?
  4. Are restaurants risky only because of weak credit, or do they default
     more often at every credit level?

AI Disclosure: I used Claude (an AI assistant made by Anthropic) to help write
and debug the cleaning and analysis code and to help draft the written report
and video outline. I reviewed and ran every step and can explain each decision.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Show full tables when printing (no "..." in the middle)
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", None)

# ── 1. LOAD ───────────────────────────────────────────────────
# Paths are built from this script's own folder, so the script runs the same
# way no matter which folder it is launched from (no hardcoded paths).
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "capstone_finance.csv"
CHART_DIR = PROJECT_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# DATA QUALITY ISSUES FOUND IN THE RAW FILE
# (from head(), info(), describe(), isnull().sum() and value_counts()):
#   1. Column names have spaces and capitals ("Loan Amount", "Credit Score").
#   2. Application Date is messy: 30 blanks; 20 junk or impossible values
#      (unknown, pending, TBD, 00/00/0000, 2025-13-01, 2025-02-30); and 53 real
#      dates typed another way (28 like 04/06/2025, 25 like "March 29 2025").
#   3. Loan Amount and Profit are stored as text with "$" and "," ("$56,500.00").
#   4. Profit has negative values written "-$84,596.43". Per the dataset card,
#      these are money the bank LOST on a defaulted loan, not typos.
#   5. Industry has 44 different spellings of 8 industries: extra spaces, wrong
#      capitals, and two misspellings ("Resturants", "constrction").
#   6. Region (text) is blank in 128 rows; Credit Score (number) is blank in 91.
#   7. 40 rows are exact duplicates: the same loan entered twice.
#   8. describe() shows Employees max = 9999 next to a median of 11. 9999 is a
#      placeholder, not a real head count (3 rows).


# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names: "Loan Amount" -> "loan_amount"
# Reason: lowercase names with no spaces are easier to type and harder to misspell.
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
# Reason: a duplicate row is the same loan entered twice. Keeping it would count
# that loan's profit or loss twice. Done first so every later count is correct.
rows_before = len(df)
df = df.drop_duplicates()
print("\nExact duplicate rows removed:", rows_before - len(df))

# Parse application_date. The file mixes three formats, so try each in turn.
# Reason: pd.to_datetime(errors="coerce") on its own guesses ONE format from the
# first row and turns the other 53 real dates (04/06/2025, "March 29 2025")
# into NaT. Trying each format keeps those real dates.
raw_dates = df["application_date"]
dates = pd.to_datetime(raw_dates, format="%Y-%m-%d", errors="coerce")
dates = dates.fillna(pd.to_datetime(raw_dates, format="%m/%d/%Y", errors="coerce"))
dates = dates.fillna(pd.to_datetime(raw_dates, format="%B %d %Y", errors="coerce"))
df["application_date"] = dates
# Blanks, junk (TBD, pending, 00/00/0000) and impossible dates (2025-13-01,
# 2025-02-30) stay NaT. I KEEP these loans instead of dropping them.
# Reason: none of my questions depend on when a loan was applied for, and each
# of these loans still has a real amount, status and profit or loss. Dropping
# them would hide real money from the bank's totals.
print("Application dates that could not be parsed (kept as NaT):",
      df["application_date"].isna().sum())

# Convert money stored as text ("$56,500.00", "-$84,596.43") to numbers
# Reason: text cannot be added or averaged. Removing "$" and "," leaves the
# minus sign in place, so losses stay negative.
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Negative amounts: negative profit means money lost on a defaulted loan.
# Check that every negative value really belongs to a Default before trusting it.
print("\nLoan status vs. negative profit:")
print(pd.crosstab(df["loan_status"], df["profit"] < 0))
# Result: every negative-profit row is a Default, and every Default is negative.
# Decision: KEEP them. These losses are exactly what this analysis is about;
# dropping them would make every loan look profitable.
print("Negative loan amounts (should be 0):", (df["loan_amount"] < 0).sum())

# Impossible values revealed by describe(): employees = 9999
# Reason: 9999 is a placeholder someone typed for "unknown". I set it to missing
# (NaN) instead of deleting the loan, because the loan's amount, status and
# profit are still real. My questions do not use employees.
print("\nLoans with employees = 9999:", (df["employees"] == 9999).sum())
df["employees"] = df["employees"].replace(9999, np.nan)

# Range checks on the other number columns. All are realistic, so no change:
#   credit_score 520-830 (scores run 300-850), interest_rate 6%-17.5%,
#   loan_amount $10,000-$500,000, term_months 12-84.
# employees = 0 is kept on purpose: a one-owner business with no staff is real.
print("Credit score range:", df["credit_score"].min(), "-", df["credit_score"].max())
print("Interest rate range:", df["interest_rate"].min(), "-", df["interest_rate"].max())
print("Loan amount range:", df["loan_amount"].min(), "-", df["loan_amount"].max())

# Missing region: fill with "Unknown"
# Reason: region is not needed for my questions. Filling keeps these loans'
# profits and losses in the bank-wide totals instead of silently dropping them.
print("\nMissing region filled with 'Unknown':", df["region"].isna().sum())
df["region"] = df["region"].fillna("Unknown")

# Missing credit_score: leave blank (NaN) ON PURPOSE.
# Reason: credit score drives Questions 1, 3 and 4. Filling with the median (689)
# would invent scores and push these loans into the 650-699 band, distorting its
# default rate. pandas leaves NaN rows out of the credit-band groups by itself,
# and these loans still count in the industry totals (Question 2).
print("Missing credit scores left blank:", df["credit_score"].isna().sum())

# Fix industry typos: spaces and capitals first, then the misspellings
# that value_counts() shows are left over
df["industry"] = df["industry"].str.strip().str.title()
print("\nIndustry spellings after strip/title:")
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print("Industries after fixing misspellings:", df["industry"].nunique())  # 8

# Final checks: one row per loan, and the category columns are clean
print("Every loan_id is unique:", df["loan_id"].is_unique)
print(df["loan_status"].value_counts())
print(df["region"].value_counts())
print("Clean shape:", df.shape)


# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# defaulted: True/False flag, so .mean() of it gives the default rate directly
df["defaulted"] = df["loan_status"] == "Default"

# credit_band: group credit scores into bands so we can compare risk levels.
# Each bin includes its right edge, so (599, 649] means scores 600-649.
band_edges = [299, 599, 649, 699, 749, 850]
band_labels = ["Below 600", "600-649", "650-699", "700-749", "750+"]
df["credit_band"] = pd.cut(df["credit_score"], bins=band_edges, labels=band_labels)

# Charts list the bands from strongest to weakest credit, so reading left to
# right means "as credit scores fall"
BAND_ORDER = band_labels[::-1]

df["application_month"] = df["application_date"].dt.month


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())

def money(amount):
    """Format dollars with the minus sign in front: -$1,234 instead of $-1,234."""
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):,.0f}"


total_lent = df["loan_amount"].sum()
total_profit = df["profit"].sum()
overall_default_rate = df["defaulted"].mean()
print(f"\nLoans: {len(df):,}   Total lent: {money(total_lent)}")
print(f"Net profit so far (earnings minus default losses): {money(total_profit)}")
print(f"Overall default rate: {overall_default_rate:.1%}")

print("\nProfit by loan status:")
print(df.groupby("loan_status")["profit"].agg(["count", "sum", "mean"]))

print("\nNet profit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))


# Chart style used on every chart: light gridlines, no top/right border,
# grey axis text. Blue = money made, red = money lost.
BLUE = "#257de0"
RED = "#ec4647"


def dollar_label(amount, unit=""):
    """Bar label like +$1.97M or -$5.43. The backslash before $ stops
    matplotlib from treating a pair of $ signs as math notation."""
    sign = "-" if amount < 0 else "+"
    return f"{sign}\\${abs(amount):.2f}{unit}"



plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": "#666666",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "grid.color": "#e7e7e7",
})


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# How does the default rate change as credit scores fall?
q1 = (
    df.groupby("credit_band", observed=True)
    .agg(loans=("loan_id", "count"),
         defaults=("defaulted", "sum"),
         default_rate=("defaulted", "mean"))
    .reindex(BAND_ORDER)
)
print("\nQ1 — Default rate by credit band:")
print(q1)
times_higher = q1.loc["Below 600", "default_rate"] / q1.loc["750+", "default_rate"]
print(f"Below-600 borrowers default {times_higher:.1f}x as often as 750+ borrowers")

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(q1.index, q1["default_rate"] * 100, color=BLUE, width=0.6)
ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in q1["default_rate"]], padding=3)
ax.axhline(overall_default_rate * 100, color="#666666", linestyle="--", linewidth=1)
ax.text(-0.4, overall_default_rate * 100 + 0.6,
        f"All loans: {overall_default_rate:.1%}", ha="left", color="#666666")
ax.yaxis.grid(True)
ax.set_axisbelow(True)
plt.title("Default Rate Rises Sharply as Credit Scores Fall")
plt.xlabel("Business owner's credit score (strongest to weakest)")
plt.ylabel("Loans in default (% of loans in band)")
plt.tight_layout()
plt.savefig(CHART_DIR / "q1_default_rate_by_credit_score.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Finding: the default rate climbs at every step down in credit score, from
# 3.3% for owners scoring 750+ to 27.3% below 600 — 8.3 times as often.


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Which industries make the bank money, and which ones lose it?
q2 = (
    df.groupby("industry")
    .agg(loans=("loan_id", "count"),
         lent=("loan_amount", "sum"),
         profit=("profit", "sum"),
         default_rate=("defaulted", "mean"),
         avg_credit_score=("credit_score", "mean"),
         avg_interest_rate=("interest_rate", "mean"))
    .sort_values("profit")
)
print("\nQ2 — Net profit by industry:")
print(q2)
losing = q2[q2["profit"] < 0]
print(f"{len(losing)} of {len(q2)} industries lose money; together they lost "
      f"{money(abs(losing['profit'].sum()))}")

fig, ax = plt.subplots(figsize=(8, 5))
colors = [RED if p < 0 else BLUE for p in q2["profit"]]
bars = ax.barh(q2.index, q2["profit"] / 1e6, color=colors, height=0.6)
ax.bar_label(bars, labels=[dollar_label(p / 1e6, "M") for p in q2["profit"]], padding=4)
ax.axvline(0, color="#191919", linewidth=0.8)
ax.xaxis.grid(True)
ax.set_axisbelow(True)
ax.margins(x=0.18)
plt.title("Net Profit to the Bank by Industry")
plt.xlabel("Net profit so far, after default losses (millions of $)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig(CHART_DIR / "q2_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Finding: Restaurants lost the bank $4.61M (19.8% default rate), wiping out 91%
# of what the three best industries earned combined (Technology +$1.97M,
# Professional Services +$1.71M, Healthcare +$1.39M = $5.07M).
# 4 of 8 industries lose money: together they lost $6.44M.


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Do riskier borrowers pay enough extra interest to cover the losses?
# Measure: net profit per $100 lent, so big and small bands compare fairly.
q3 = (
    df.groupby("credit_band", observed=True)
    .agg(loans=("loan_id", "count"),
         avg_interest_rate=("interest_rate", "mean"),
         lent=("loan_amount", "sum"),
         profit=("profit", "sum"),
         default_rate=("defaulted", "mean"))
    .reindex(BAND_ORDER)
)
q3["profit_per_100"] = q3["profit"] / q3["lent"] * 100
print("\nQ3 — Interest rate vs. profit by credit band:")
print(q3)
# Does the bank charge riskier borrowers more? (close to -1 = yes, strongly)
print("Correlation between credit score and interest rate:",
      round(df["credit_score"].corr(df["interest_rate"]), 2))

# What if the bank had not lent to owners scoring below 650?
# (Loans with a missing score are kept: "NaN < 650" is False.)
below_650 = df["credit_score"] < 650
print(f"Net profit from loans scored below 650: {money(df.loc[below_650, 'profit'].sum())}")
print(f"Net profit from all other loans:        {money(df.loc[~below_650, 'profit'].sum())}")

fig, ax = plt.subplots(figsize=(8, 5))
colors = [RED if p < 0 else BLUE for p in q3["profit_per_100"]]
bars = ax.bar(range(len(q3)), q3["profit_per_100"], color=colors, width=0.6)
ax.bar_label(bars, labels=[dollar_label(p) for p in q3["profit_per_100"]], padding=3)
ax.axhline(0, color="#191919", linewidth=0.8)
# Put each band's average interest rate under its name, so both numbers show
# on one axis (no second y-axis)
ax.set_xticks(range(len(q3)))
ax.set_xticklabels([f"{band}\navg rate {rate:.1f}%"
                    for band, rate in zip(q3.index, q3["avg_interest_rate"])])
ax.yaxis.grid(True)
ax.set_axisbelow(True)
ax.margins(y=0.15)
plt.title("Higher Interest Rates Don't Cover the Losses on Weaker Credit")
plt.xlabel("Business owner's credit score and average interest rate charged")
plt.ylabel("Net profit per \\$100 lent (dollars)")
plt.tight_layout()
plt.savefig(CHART_DIR / "q3_profit_per_100_by_credit_score.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Finding: owners scoring below 600 pay 14.4% interest, double the 7.2% that
# 750+ owners pay, yet the bank still loses $5.43 on every $100 lent to them.
# Every band below 700 loses money. Loans scored below 650 lost $3.96M; without
# them the portfolio would show a $2.83M profit instead of a $1.13M loss.


# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Are restaurants risky only because of weak credit, or do they default more
# often at every credit level? If restaurant owners had lower credit scores,
# credit-based pricing would already handle it. If not, industry is a separate
# risk that the bank is not pricing.
print("\nQ4 — Average credit score and interest rate by industry:")
print(q2[["avg_credit_score", "avg_interest_rate", "default_rate"]].round(2))

q4 = df.pivot_table(index="industry", columns="credit_band", values="defaulted",
                    aggfunc="mean", observed=True)[BAND_ORDER]
q4 = q4.loc[q2.sort_values("default_rate", ascending=False).index]
q4_counts = pd.crosstab(df["industry"], df["credit_band"])
print("Default rate by industry and credit band:")
print((q4 * 100).round(1))
print("Smallest group size in the table:", q4_counts.values.min(), "loans")
print("Restaurants have the highest default rate in every credit band:",
      (q4.idxmax() == "Restaurants").all())

fig, ax = plt.subplots(figsize=(9, 5.5))
cell_labels = (q4 * 100).round(0).astype(int).astype(str) + "%"
sns.heatmap(q4 * 100, annot=cell_labels, fmt="", cmap="Blues",
            linewidths=2, linecolor="white",
            cbar_kws={"label": "Default rate (%)"}, ax=ax)
plt.title("Restaurants Default Most at Every Credit Level")
plt.xlabel("Business owner's credit score (strongest to weakest)")
plt.ylabel("Industry (highest overall default rate at top)")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(CHART_DIR / "q4_default_rate_industry_by_credit.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Finding: average credit scores are nearly the same in every industry (685-691),
# yet restaurants have the highest default rate in every credit band. A restaurant
# owner with a 750+ score defaults 9.8% of the time, about as often as a typical
# 650-699 borrower (10.5%), while restaurants pay only about 1 point more interest
# than Technology (11.0% vs 10.0%).


# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(PROJECT_DIR / "data" / "clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
