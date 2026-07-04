import polars as pl
import pyfixest as pf

from plotnine import *
from mizani.formatters import percent_format


# --- Helper functions ---
def annualize_return(monthly_return):
    """Annualize a monthly return (scalar or column expression) by compounding."""
    return (1 + monthly_return) ** 12 - 1


def estimate_capm(data):
    """Estimate the CAPM regression for a single security.

    Parameters
    ----------
    data : pl.DataFrame
        Must contain `ret_excess` and `mkt_excess` columns.

    Returns
    -------
    pl.DataFrame
        Columns: coefficient, estimate, t_statistic.
    """
    coefs = pf.feols("ret_excess ~ mkt_excess", data=data).tidy()
    return pl.DataFrame(
        {
            "coefficient": coefs.index.tolist(),
            "estimate": coefs["Estimate"].to_numpy(),
            "t_statistic": coefs["t value"].to_numpy(),
        }
    ).with_columns(
        coefficient=pl.when(pl.col("coefficient") == "Intercept")
        .then(pl.lit("alpha"))
        .otherwise(pl.col("coefficient"))
    )


# --- Build the data, then run the regression ---
returns_monthly = pl.read_parquet("data/analysis/returns_monthly.parquet")
factors_ff5_monthly = pl.read_parquet("data/analysis/factors_ff5_monthly.parquet")

returns_excess_monthly = returns_monthly.join(
    factors_ff5_monthly, how="left", on="date"
).with_columns(ret_excess=pl.col("ret") - pl.col("risk_free"))

# --- From one regression to many ---
# 1. Copy-paste 30 times (don't do this)
estimate_capm(returns_excess_monthly.filter(pl.col("symbol") == "AAPL"))
estimate_capm(returns_excess_monthly.filter(pl.col("symbol") == "MSFT"))
# ... 28 more ...

# 2. A for-loop (usually does the trick)
results = []
for sym in returns_excess_monthly["symbol"].unique():
    sub = returns_excess_monthly.filter(pl.col("symbol") == sym)
    results.append(estimate_capm(sub).with_columns(symbol=pl.lit(sym)))
capm_results = pl.concat(results)

# 3. partition_by + comprehension (this is the modern way to go!)
capm_results = pl.concat(
    [
        estimate_capm(group).with_columns(symbol=pl.lit(group["symbol"][0]))
        for group in returns_excess_monthly.partition_by("symbol")
    ]
)

# A single polars chain to shape the result
capm_results = capm_results.select(
    ["symbol", "coefficient", "estimate", "t_statistic"]
).with_columns(
    coefficient=pl.when(pl.col("coefficient") == "mkt_excess")
    .then(pl.lit("beta"))
    .otherwise(pl.col("coefficient"))
)

# --- The alpha-beta cross-section plot ---
capm_wide = capm_results.pivot(
    index="symbol", on="coefficient", values=["estimate", "t_statistic"]
).with_columns(
    is_alpha_significant=pl.col("t_statistic_alpha").abs() >= 1.96,
    alpha_annualized=annualize_return(pl.col("estimate_alpha")),
)

capm_figure = (
    ggplot(
        capm_wide,
        aes(
            x="estimate_beta",
            y="alpha_annualized",
            color="is_alpha_significant",
            label="symbol",
        ),
    )
    + geom_point(size=2)
    + geom_text(nudge_y=0.01)
    + scale_y_continuous(labels=percent_format())
    + labs(
        x="Beta",
        y="Annualized alpha",
        color="Alpha significant",
        title="CAPM alphas and betas for Dow index constituents",
    )
)

capm_figure.save("figures/capm_figure.png", width=8, height=6, dpi=300)


# --- Rolling-window CAPM betas ---
def estimate_capm_rolling(data):
    """Estimate the CAPM and tag the result with the window's end date."""
    return estimate_capm(data).with_columns(date=pl.lit(data["date"].max()))


def roll_capm_estimation(data, months=60, min_obs=48):
    """Estimate the CAPM over trailing `months`-long windows, one per month."""
    data = data.sort("date")
    starts = data["date"].dt.offset_by(f"-{months - 1}mo")
    results = []
    for start, end in zip(starts, data["date"]):
        window = data.filter(pl.col("date").is_between(start, end))
        if window.height >= min_obs:
            results.append(estimate_capm(window).with_columns(date=pl.lit(end)))
    return pl.concat(results) if results else pl.DataFrame()


# --- Plot a beta time series for one stock ---
aapl = returns_excess_monthly.filter(pl.col("symbol") == "AAPL")

rolling = roll_capm_estimation(aapl, months=60)

beta_ts = rolling.filter(pl.col("coefficient") == "mkt_excess")


# --- Now do it for every stock ---
def roll_capm_for_all_stocks(returns_data, months=60):
    return pl.concat(
        [
            roll_capm_estimation(group, months=months).with_columns(
                symbol=pl.lit(group["symbol"][0])
            )
            for group in returns_data.partition_by("symbol")
        ]
    )


# --- Make it faster, and prove it: sequential vs parallel ---
import time

groups = returns_excess_monthly.partition_by("symbol")

start = time.time()
betas_seq = pl.concat(
    [
        roll_capm_estimation(g).with_columns(symbol=pl.lit(g["symbol"][0]))
        for g in groups
    ]
)
print(f"Sequential: {time.time() - start:.1f} s")

from joblib import Parallel, delayed, cpu_count

n_cores = cpu_count() - 1

start = time.time()
results = Parallel(n_jobs=n_cores)(
    delayed(
        lambda g: roll_capm_estimation(g).with_columns(symbol=pl.lit(g["symbol"][0]))
    )(g)
    for g in groups
)
betas_par = pl.concat(results)
print(f"Parallel ({n_cores} cores): {time.time() - start:.1f} s")

# -- Even faster: use vectorized version

import tidyfinance as tf

start = time.time()
results = tf.estimate_betas(
    data=returns_excess_monthly,
    model="ret_excess ~ mkt_excess",
    lookback=60,
    min_obs=48,
    id_col="symbol",
)
print(f"Vectorized: {time.time() - start:.1f} s")
