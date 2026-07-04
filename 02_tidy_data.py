import polars as pl
from plotnine import *
from mizani.formatters import percent_format

# --- Fama-French 5 factors ---

# Read the archived raw factors — data/raw/ is read-only
factors_ff5_monthly_raw = pl.read_csv("data/raw/factors_ff5_monthly.csv")

factors_ff5_monthly = (
    factors_ff5_monthly_raw
    # Values carry leading spaces and read as strings → trim and cast to float
    .with_columns(pl.exclude("Date").cast(pl.String).str.strip_chars().cast(pl.Float64))
    # The code 192607 packs year and month → a proper month-start date
    .with_columns(date=(pl.col("Date").cast(pl.String) + "01").str.to_date("%Y%m%d"))
    .drop("Date")
    # Standardize names: lower case, Mkt-RF → mkt_excess, RF → risk_free
    .rename(lambda c: c.lower())
    .rename({"mkt-rf": "mkt_excess", "rf": "risk_free"})
    # -99.99 / -999 are missing codes; returns are in percent
    .with_columns(pl.exclude("date").replace({-99.99: None, -999: None}) / 100)
    .select(pl.col("date"), pl.exclude("date"))
    # Only take subset of data
    .filter(pl.col("date").dt.year().is_between(1960, 2025))
)

# Pivot longer so every factor lands on one chart
factors_long = factors_ff5_monthly.unpivot(
    index="date", variable_name="factor", value_name="return"
)

figure_factors = (
    ggplot(factors_long, aes(x="return", fill="factor"))
    + geom_density(alpha=0.5, position="identity")
    + labs(
        x="",
        y="",
        fill="Factor",
        title="Distribution of monthly Fama-French factor returns",
    )
    + scale_x_continuous(labels=percent_format())
    + theme_minimal()
    + geom_vline(xintercept=0, linetype="dashed")
    + facet_wrap("factor", scales="free_y")
)
figure_factors.save("figures/factors_figure.png", width=8, height=6, dpi=300)


# Alternative: if we use the processed data then tidying is only the filter
# factors_ff5_monthly = pl.read_parquet("data/raw/factors_ff5_monthly.parquet").filter(
#     pl.col("date").dt.year().is_between(1960, 2025)
# )

factors_ff5_monthly.write_parquet("data/analysis/factors_ff5_monthly.parquet")


# --- Dow Jones prices -> daily & monthly returns ---
def calculate_returns(prices):
    """Compute simple returns from a price series or column expression."""
    return prices / prices.shift(1) - 1


prices_daily = pl.read_parquet("data/raw/prices_daily.parquet")

returns_daily = (
    prices_daily.sort(["symbol", "date"])
    .with_columns(ret=calculate_returns(pl.col("adjusted_close")).over("symbol"))
    .select(["symbol", "date", "ret"])
    .drop_nulls("ret")
)
returns_daily.write_parquet("data/analysis/returns_daily.parquet")

returns_monthly = (
    prices_daily.sort(["symbol", "date"])
    .with_columns(month=pl.col("date").dt.truncate("1mo").cast(pl.Date))
    .group_by(["symbol", "month"], maintain_order=True)
    .agg(adjusted_close=pl.col("adjusted_close").last())
    .rename({"month": "date"})
    .sort(["symbol", "date"])
    .with_columns(ret=calculate_returns(pl.col("adjusted_close")).over("symbol"))
    .drop_nulls("ret")
    .select(["symbol", "date", "ret"])
)

returns_monthly.write_parquet("data/analysis/returns_monthly.parquet")

# --- 49 Fama-French industry portfolios ---
# 49 industry portfolios: column names carry trailing spaces and -0.9999 is Ken
# French's missing-value sentinel -> clean the names, cast the date, null the
# sentinel, and stack to tidy long form (one row per industry-month)
industry_portfolios_monthly = pl.read_parquet(
    "data/raw/industry_portfolios_monthly.parquet"
)
industries_long = (
    industry_portfolios_monthly.rename(
        {c: c.strip() for c in industry_portfolios_monthly.columns}
    )
    .with_columns(pl.col("date").cast(pl.Date))
    .unpivot(index="date", variable_name="industry", value_name="ret")
    .with_columns(
        ret=pl.when(pl.col("ret") <= -0.99).then(None).otherwise(pl.col("ret"))
    )
)
industries_long.write_parquet("data/analysis/industry_portfolios_monthly.parquet")
