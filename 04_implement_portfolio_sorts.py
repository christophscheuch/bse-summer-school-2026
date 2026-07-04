import polars as pl

# --- Load data & build the sorting variable (lagged beta) ---
# These data are synthetic and simulated using a structural framework based on
# Fama-French 5 factor model
crsp_monthly = pl.read_parquet("data/analysis/crsp_monthly.parquet")
beta_monthly = pl.read_parquet("data/analysis/beta_monthly.parquet")
compustat = pl.read_parquet("data/analysis/compustat_annual.parquet")

# These are the original data that we downloaded and tidied before
factors_ff5_monthly = pl.read_parquet("data/analysis/factors_ff5_monthly.parquet")

# lagged market beta = the sorting variable known at the start of each month
betas = (
    beta_monthly.filter(pl.col("coefficient") == "mkt_excess")
    .select(["permno", "date", "estimate"])
    .rename({"estimate": "beta"})
    .sort(["permno", "date"])
    .with_columns(beta_lag=pl.col("beta").shift(1).over("permno"))
)

data_for_sorts = (
    crsp_monthly.join(
        betas.select(["permno", "date", "beta_lag"]), on=["permno", "date"]
    )
    .select(["permno", "date", "ret_excess", "mktcap_lag", "beta_lag"])
    .drop_nulls()
)


# --- A reusable assignment function ---
def assign_portfolio(sorting_variable, n_portfolios):
    """Assign each stock to a portfolio bin between breakpoints."""
    return pl.col(sorting_variable).qcut(
        n_portfolios,
        labels=[str(i) for i in range(1, n_portfolios + 1)],
        allow_duplicates=True,
    )


# --- Your first sort: beta-sorted portfolios ---
import pyfixest as pf

beta_portfolios = (
    data_for_sorts.with_columns(
        portfolio=assign_portfolio("beta_lag", n_portfolios=10).over("date")
    ).group_by(["portfolio", "date"])
    # value-weighted mean of ret_excess
    .agg(
        ret=(pl.col("ret_excess") * pl.col("mktcap_lag")).sum()
        / pl.col("mktcap_lag").sum()
    )
)

# Build the long-short series: low-beta (1) minus high-beta (10)
beta_longshort = beta_portfolios.pivot(
    values="ret", index="date", on="portfolio"
).with_columns(long_short=pl.col("1") - pl.col("10"))

# Newey-West t-test (6 lags)
model_fit = pf.feols(
    "long_short ~ 1",
    data=beta_longshort,
    vcov="NW",
    vcov_kwargs={"lag": 6, "time_id": "date"},
)
model_fit.summary()


# --- Robustness: portfolio count x weighting scheme ---
def beta_longshort_stats(n_portfolios, value_weighted):
    # value-weighted OR equal-weighted mean of ret_excess
    if value_weighted:
        ret_expr = (pl.col("ret_excess") * pl.col("mktcap_lag")).sum() / pl.col(
            "mktcap_lag"
        ).sum()
    else:
        ret_expr = pl.col("ret_excess").mean()

    portfolios = (
        data_for_sorts.with_columns(
            portfolio=assign_portfolio("beta_lag", n_portfolios=n_portfolios).over(
                "date"
            )
        )
        .group_by(["portfolio", "date"])
        .agg(ret=ret_expr)
    )

    long_short = portfolios.pivot(
        values="ret", index="date", on="portfolio"
    ).with_columns(long_short=pl.col("1") - pl.col(str(n_portfolios)))

    model_fit = pf.feols(
        "long_short ~ 1",
        data=long_short,
        vcov="NW",
        vcov_kwargs={"lag": 6, "time_id": "date"},
    )
    return model_fit.coef()["Intercept"], model_fit.tstat()["Intercept"]


comparison_beta_sorts = pl.DataFrame(
    [
        ("10, value-weighted", *beta_longshort_stats(10, True)),
        ("10, equal-weighted", *beta_longshort_stats(10, False)),
        ("5, value-weighted", *beta_longshort_stats(5, True)),
        ("5, equal-weighted", *beta_longshort_stats(5, False)),
    ],
    schema=["specification", "estimate", "t_stat"],
    orient="row",
)
comparison_beta_sorts.write_csv("tables/beta_sort_comparison.csv")

# --- Value-premium inputs: size & book-to-market ---
# size = market cap measured in June; the sort takes effect the following month
size = (
    crsp_monthly.filter(pl.col("date").dt.month() == 6)
    .with_columns(sorting_date=pl.col("date").dt.offset_by("1mo"))
    .select(["permno", "exchange", "industry", "sorting_date", "mktcap"])
    .rename({"mktcap": "me"})
)

# market equity at end of December feeds the book-to-market denominator
market_equity = (
    crsp_monthly.filter(pl.col("date").dt.month() == 12)
    .with_columns(sorting_date=pl.col("date").dt.offset_by("7mo"))
    .select(["permno", "gvkey", "sorting_date", "mktcap"])
    .rename({"mktcap": "me_dec"})
)

book_to_market = (
    compustat.with_columns(sorting_date=pl.date(pl.col("datadate").dt.year() + 1, 7, 1))
    .join(market_equity, how="inner", on=["gvkey", "sorting_date"])
    .with_columns(bm=pl.col("be") / pl.col("me_dec"))
    .select(["permno", "sorting_date", "bm"])
)

sorting_variables = (
    size.join(book_to_market, how="inner", on=["permno", "sorting_date"])
    .drop_nulls(["me", "bm"])
    .unique(subset=["permno", "sorting_date"])
)

# monthly returns mapped to the July-to-June period each sort governs
portfolios_returns = crsp_monthly.with_columns(
    sorting_date=pl.when(pl.col("date").dt.month() >= 7)
    .then(pl.date(pl.col("date").dt.year(), 7, 1))
    .otherwise(pl.date(pl.col("date").dt.year() - 1, 7, 1))
).select(["permno", "sorting_date", "date", "ret_excess", "mktcap_lag"])

# --- Independent bivariate sorts ---
value_portfolios_indep = (
    sorting_variables.with_columns(
        portfolio_bm=assign_portfolio("bm", n_portfolios=3).over("sorting_date"),
        # assign portfolio_me independently of portfolio_bm
        portfolio_me=assign_portfolio("me", n_portfolios=3).over("sorting_date"),
    )
    # merge with monthly returns - already done for you in `portfolios_returns`
    .join(portfolios_returns, on=["permno", "sorting_date"])
    .group_by(["date", "portfolio_bm", "portfolio_me"])
    .agg(
        ret=(pl.col("ret_excess") * pl.col("mktcap_lag")).sum()
        / pl.col("mktcap_lag").sum()
    )
)

value_premium_indep = (
    value_portfolios_indep.group_by(["date", "portfolio_bm"])
    .agg(ret=pl.col("ret").mean())
    .group_by("date")
    .agg(
        # high B/M (top portfolio) minus low B/M (bottom portfolio)
        value_premium=(
            pl.col("ret")
            .filter(pl.col("portfolio_bm") == pl.col("portfolio_bm").max())
            .mean()
            - pl.col("ret")
            .filter(pl.col("portfolio_bm") == pl.col("portfolio_bm").min())
            .mean()
        )
    )
    .select(pl.col("value_premium").mean())
)

# --- Dependent bivariate sorts ---
value_portfolios_dep = (
    sorting_variables.with_columns(
        portfolio_me=assign_portfolio("me", n_portfolios=3).over("sorting_date")
    )
    # sort by bm *within* each size bucket: partition by sorting_date AND portfolio_me
    .with_columns(
        portfolio_bm=assign_portfolio("bm", n_portfolios=3).over(
            ["sorting_date", "portfolio_me"]
        )
    )
    .join(portfolios_returns, on=["permno", "sorting_date"])
    .group_by(["date", "portfolio_bm", "portfolio_me"])
    .agg(
        ret=(pl.col("ret_excess") * pl.col("mktcap_lag")).sum()
        / pl.col("mktcap_lag").sum()
    )
)

# Compute the value premium exactly as in the independent case
value_premium_dep = (
    value_portfolios_dep.group_by(["date", "portfolio_bm"])
    .agg(ret=pl.col("ret").mean())
    .group_by("date")
    .agg(
        value_premium=(
            pl.col("ret")
            .filter(pl.col("portfolio_bm") == pl.col("portfolio_bm").max())
            .mean()
            - pl.col("ret")
            .filter(pl.col("portfolio_bm") == pl.col("portfolio_bm").min())
            .mean()
        )
    )
    .select(pl.col("value_premium").mean())
)

# --- Compare to the published HML ---
hml_published = factors_ff5_monthly["hml"].mean()

comparison_value_premium = pl.DataFrame(
    {
        "design": ["Independent", "Dependent", "Published HML"],
        "value_premium": [
            value_premium_indep.item(),
            value_premium_dep.item(),
            hml_published,
        ],
    }
)
comparison_value_premium.write_csv("tables/value_premium_comparison.csv")


# --- Extend assign_portfolio(): NYSE-only breakpoints ---


# Careful: we overwrite the existing function, so the above code breaks!
def assign_portfolio(data, sorting_variable, percentiles):
    """Assign portfolios using NYSE-only breakpoints at the given percentiles."""
    series = data.filter(pl.col("exchange") == "NYSE").get_column(sorting_variable)
    breakpoints = sorted(
        {series.quantile(p, interpolation="linear") for p in percentiles}
    )
    return data.select(
        pl.col(sorting_variable)
        .cut(
            breakpoints[1:-1],
            labels=[str(i) for i in range(1, len(breakpoints))],
            left_closed=True,
        )
        .cast(pl.String)
        .cast(pl.Int64)
    ).to_series()


# --- Add profitability & investment ---
# extend the FF timing variables with profitability and investment
other_sorting_variables = (
    compustat.with_columns(sorting_date=pl.date(pl.col("datadate").dt.year() + 1, 7, 1))
    .join(market_equity, how="inner", on=["gvkey", "sorting_date"])
    .with_columns(bm=pl.col("be") / pl.col("me_dec"))
    .select(["permno", "sorting_date", "bm", "op", "inv"])
)

sorting_variables_ff = (
    size.join(other_sorting_variables, how="inner", on=["permno", "sorting_date"])
    .drop_nulls(["me", "bm", "op", "inv"])
    .unique(subset=["permno", "sorting_date"])
)

# --- Sort into portfolios ---
# size: one independent median sort per sorting date, then stack the groups
portfolios_size = pl.concat(
    [
        group.with_columns(portfolio_size=assign_portfolio(group, "me", [0, 0.5, 1]))
        for _, group in sorting_variables_ff.group_by("sorting_date")
    ]
)

# value, profitability, investment: dependent 30/70 sorts *within* size
portfolios = (
    pl.concat(
        [
            group.with_columns(
                portfolio_bm=assign_portfolio(group, "bm", [0, 0.3, 0.7, 1]),
                portfolio_op=assign_portfolio(group, "op", [0, 0.3, 0.7, 1]),
                portfolio_inv=assign_portfolio(group, "inv", [0, 0.3, 0.7, 1]),
            )
            for _, group in portfolios_size.group_by(["sorting_date", "portfolio_size"])
        ]
    ).select(
        [
            "permno",
            "sorting_date",
            "portfolio_size",
            "portfolio_bm",
            "portfolio_op",
            "portfolio_inv",
        ]
    )
    # attach the monthly returns governed by each sort
    .join(portfolios_returns, on=["permno", "sorting_date"])
)


# --- Build the factors ---
def value_weighted_returns(keys):
    return portfolios.group_by(keys + ["date"]).agg(
        ret=(pl.col("ret_excess") * pl.col("mktcap_lag")).sum()
        / pl.col("mktcap_lag").sum()
    )


portfolios_value = value_weighted_returns(["portfolio_size", "portfolio_bm"])
portfolios_profitability = value_weighted_returns(["portfolio_size", "portfolio_op"])
portfolios_investment = value_weighted_returns(["portfolio_size", "portfolio_inv"])

# value factor: high minus low B/M, averaged across the two size groups
factors_value = portfolios_value.group_by("date").agg(
    hml_replicated=(
        pl.col("ret").filter(pl.col("portfolio_bm") == 3).mean()
        - pl.col("ret").filter(pl.col("portfolio_bm") == 1).mean()
    )
)

# size factor: small minus big, averaged across ALL nine portfolios
factors_size = (
    pl.concat(
        [
            portfolios_value.select(["portfolio_size", "date", "ret"]),
            portfolios_profitability.select(["portfolio_size", "date", "ret"]),
            portfolios_investment.select(["portfolio_size", "date", "ret"]),
        ]
    )
    .group_by("date")
    .agg(
        smb_replicated=(
            pl.col("ret").filter(pl.col("portfolio_size") == 1).mean()
            - pl.col("ret").filter(pl.col("portfolio_size") == 2).mean()
        )
    )
)

factors_replicated = factors_size.join(factors_value, how="inner", on="date")

# --- Evaluate the replication ---
test = factors_replicated.join(
    factors_ff5_monthly, how="inner", on="date"
).with_columns(pl.col(pl.Float64).round(4))


def evaluation_stats(model_fit, slope):
    """Collect intercept & slope estimates and t-statistics in one table."""
    return pl.DataFrame(
        {
            "term": ["Intercept", slope],
            "estimate": [model_fit.coef()["Intercept"], model_fit.coef()[slope]],
            "t_stat": [model_fit.tstat()["Intercept"], model_fit.tstat()[slope]],
        }
    )


# size factor: published SMB on our replica
eval_smb = pf.feols("smb ~ smb_replicated", data=test)
evaluation_stats(eval_smb, "smb_replicated").write_csv("tables/eval_smb.csv")

# value factor: published HML on our replica
eval_hml = pf.feols("hml ~ hml_replicated", data=test)
evaluation_stats(eval_hml, "hml_replicated").write_csv("tables/eval_hml.csv")
eval_hml.summary()

# --- p-Hacking: helper functions ---
from joblib import Parallel, delayed, cpu_count
from itertools import product


def assign_portfolio(data, exchanges, sorting_variable, n_portfolios):
    """Assign portfolios using breakpoints from the chosen exchanges."""
    quantiles = [i / n_portfolios for i in range(n_portfolios + 1)]
    subset = data.filter(pl.col("exchange").is_in(exchanges))
    breakpoints = [
        subset[sorting_variable].quantile(q, interpolation="linear") for q in quantiles
    ]
    breakpoints = sorted(set(breakpoints))
    breakpoints[0], breakpoints[-1] = float("-inf"), float("inf")
    return data.select(
        pl.col(sorting_variable)
        .cut(
            breakpoints[1:-1],
            labels=[str(i) for i in range(1, len(breakpoints))],
            left_closed=True,
        )
        .cast(pl.String)
        .cast(pl.Int64)
    ).to_series()


def calculate_returns(value_weighted):
    # value-weighted OR equal-weighted mean of ret_excess
    if value_weighted:
        return (pl.col("ret_excess") * pl.col("mktcap_lag")).sum() / pl.col(
            "mktcap_lag"
        ).sum()
    return pl.col("ret_excess").mean()


def compute_value_premium(
    n_portfolios=5,
    exchanges=["NYSE", "NASDAQ", "AMEX"],
    value_weighted=True,
    sorting_variables=None,
    returns=None,
):
    # assign B/M portfolios on the annual cross-section, then stack the groups
    assigned = pl.concat(
        [
            group.with_columns(
                portfolio=assign_portfolio(group, exchanges, "bm", n_portfolios)
            )
            for _, group in sorting_variables.group_by("sorting_date")
        ]
    )

    value_premium = (
        assigned
        # attach the monthly returns governed by each sort
        .join(returns, on=["permno", "sorting_date"])
        .group_by(["portfolio", "date"])
        .agg(ret=calculate_returns(value_weighted))
        .group_by("date")
        .agg(
            # high B/M (top portfolio) minus low B/M (bottom portfolio)
            value_premium=(
                pl.col("ret")
                .filter(pl.col("portfolio") == pl.col("portfolio").max())
                .mean()
                - pl.col("ret")
                .filter(pl.col("portfolio") == pl.col("portfolio").min())
                .mean()
            )
        )
    )

    # Newey-West t-test of the average premium (3 lags)
    nw = pf.feols(
        "value_premium ~ 1",
        data=value_premium,
        vcov="NW",
        vcov_kwargs={"lag": 3, "time_id": "date"},
    )

    # CAPM-alpha of the premium
    capm_data = value_premium.join(factors_ff5_monthly, on="date", how="left")
    capm = pf.feols(
        "value_premium ~ mkt_excess",
        data=capm_data,
        vcov="NW",
        vcov_kwargs={"lag": 3, "time_id": "date"},
    )

    return pl.DataFrame(
        {
            "test": ["Newey-West", "CAPM-alpha"],
            "estimate": [nw.coef()["Intercept"], capm.coef()["Intercept"]],
            "t_stat": [nw.tstat()["Intercept"], capm.tstat()["Intercept"]],
        }
    )


# --- p-Hacking: the full grid ---
n_portfolios = [2, 5, 10]
exchanges = [["NYSE"], ["NYSE", "NASDAQ", "AMEX"]]
value_weighted = [True, False]
samples = [
    sorting_variables,
    sorting_variables.filter(pl.col("industry") != "Finance"),
    sorting_variables.filter(pl.col("sorting_date") < pl.date(1990, 7, 1)),
    sorting_variables.filter(pl.col("sorting_date") >= pl.date(1990, 7, 1)),
]

# build the full Cartesian product of options (3 × 2 × 2 × 4 = 48)
p_hacking_setup = list(product(n_portfolios, exchanges, value_weighted, samples))

n_cores = cpu_count() - 1
p_hacking_results = pl.concat(
    Parallel(n_jobs=n_cores)(
        delayed(compute_value_premium)(x, y, z, sv, portfolios_returns)
        for x, y, z, sv in p_hacking_setup
    )
)
p_hacking_results.write_csv("tables/p_hacking_results.csv")

# --- p-Hacking: visualise ---
from plotnine import ggplot, aes, geom_histogram, geom_vline, labs

p_hacking_nw = p_hacking_results.filter(pl.col("test") == "Newey-West").with_columns(
    is_significant=pl.col("t_stat").abs() >= 1.96
)

hml_mean = factors_ff5_monthly["hml"].mean()
fig_p_hacking_nw = (
    ggplot(p_hacking_nw, aes(x="estimate", fill="is_significant"))
    + geom_histogram(binwidth=0.001)
    + geom_vline(xintercept=hml_mean)
    + labs(
        x="Value premium",
        y="Count",
        fill="Significant at 95%?",
        title="Value premiums across 48 specifications",
    )
)
fig_p_hacking_nw.save("figures/p_hacking_nw.png", width=8, height=6, dpi=300)

p_hacking_capm = p_hacking_results.filter(pl.col("test") == "CAPM-alpha").with_columns(
    is_significant=pl.col("t_stat").abs() >= 1.96
)

# CAPM-alpha of the published HML, for a like-for-like reference line
hml_capm_alpha = pf.feols(
    "hml ~ mkt_excess",
    data=factors_ff5_monthly,
    vcov="NW",
    vcov_kwargs={"lag": 3, "time_id": "date"},
).coef()["Intercept"]

fig_p_hacking_capm = (
    ggplot(p_hacking_capm, aes(x="estimate", fill="is_significant"))
    + geom_histogram(binwidth=0.001)
    + geom_vline(xintercept=hml_capm_alpha)
    + labs(
        x="Premium",
        y="Count",
        fill="Significant at 95%?",
        title="CAPM-alphas of the value factor across 48 specifications",
    )
)
fig_p_hacking_capm.save("figures/p_hacking_capm.png", width=8, height=6, dpi=300)

# --- Sensitivity of the asset-growth premium ---

ag_monthly = pl.read_parquet("data/analysis/ag_monthly.parquet")
ag_with_factors = ag_monthly.join(factors_ff5_monthly, on="date", how="inner")


def compute_ag_alpha(spec_data):
    fit = pf.feols("ret ~ mkt_excess + hml + smb", data=spec_data)
    alpha = fit.coef()["Intercept"] * 12
    t_stat = fit.tstat()["Intercept"]
    return spec_data["id"][0], alpha, t_stat


# split into small per-spec frames *before* handing work to the workers - each
# worker then only receives the rows it needs, not the full ag_with_factors table
ag_spec_groups = ag_with_factors.partition_by("id")

ag_alpha = pl.DataFrame(
    Parallel(n_jobs=n_cores)(
        delayed(compute_ag_alpha)(spec_data) for spec_data in ag_spec_groups
    ),
    schema=["id", "alpha", "t_stat"],
    orient="row",
).with_columns(is_significant=pl.col("t_stat").abs() >= 1.96)
ag_alpha.write_csv("tables/ag_alpha.csv")

# --- Visualise the alpha distribution ---
cooper_vw_alpha = 0.084  # @cooper2008, Table II Panel C, value-weighted decile

fig_ag_alpha = (
    ggplot(ag_alpha, aes(x="alpha", fill="is_significant"))
    + geom_histogram(binwidth=0.01, color="white")
    + geom_vline(xintercept=0, linetype="dashed")
    + geom_vline(xintercept=cooper_vw_alpha, linetype="dotted", color="darkred")
    + labs(
        x="Annualized alpha",
        y="Count",
        fill="Significant at 95%?",
        title=f"Asset-growth factor: FF3 alphas across {ag_alpha.height} specifications",
    )
)
fig_ag_alpha.save("figures/ag_alpha.png", width=8, height=6, dpi=300)
