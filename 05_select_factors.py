import numpy as np
import polars as pl

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from plotnine import *

# fix the seed up front so every run gets identical results - do we need it though?
np.random.seed(42)

# --- Load the data ----------------------------------------------------------

# predictors 1: 49 Tidy Finance factor-library series
factor_library_monthly = pl.read_parquet("data/analysis/factor_library_monthly.parquet")

# predictors 2: 212 Open Source Asset Pricing anomaly portfolios (tidied in step 02)
osap_monthly = pl.read_parquet("data/analysis/osap_monthly.parquet")

# test assets: 49 Fama-French industry portfolios, tidy long form (tidied in step 02)
industries_long = pl.read_parquet("data/analysis/industry_portfolios_monthly.parquet")

# FF5 (built earlier this week): market, SMB, HML, RMW, CMA, and the risk-free rate
factors_ff5_monthly = pl.read_parquet("data/analysis/factors_ff5_monthly.parquet")

# --- Pre-process: reshape the factors ---------------------------------------

# The factor library arrives stacked. Pivot it wide, then append the five
# Fama-French factors and the 212 Open Source portfolios (266 factors in one
# wide table).
factors_wide = (
    factor_library_monthly.select(["date", "sorting_variable", "ret"])
    .pivot(on="sorting_variable", index="date", values="ret")
    # add the five Fama-French factors
    .join(
        factors_ff5_monthly.select(
            ["date", "mkt_excess", "smb", "hml", "rmw", "cma"]
        ).rename({"mkt_excess": "mkt"}),
        on="date",
        how="left",
    )
    # add the 212 Open Source anomaly portfolios
    .join(osap_monthly, on="date", how="left")
    .sort("date")
)

# --- Pre-process: the target is excess returns ------------------------------

industries_excess = (
    industries_long
    # subtract the risk-free rate -> excess returns (the target we price)
    .join(factors_ff5_monthly.select(["date", "risk_free"]), on="date", how="left")
    .with_columns(ret_excess=pl.col("ret") - pl.col("risk_free"))
    .select(["date", "industry", "ret_excess"])
)

# --- Build the pooled panel -------------------------------------------------

factor_columns = [c for c in factors_wide.columns if c != "date"]

data = (
    industries_excess.join(factors_wide, on="date", how="inner")
    # a missing factor = no position that month -> zero (keeps the full history)
    .with_columns(pl.col(factor_columns).fill_null(0.0))
    .filter(pl.col("ret_excess").is_not_null())
    .sort(["date", "industry"])
)

# --- Split the sample in time -----------------------------------------------

# With time-series data we never shuffle: the test set must lie in the future of
# the training set. We hold out the last 20% of months.
split_date = data["date"].quantile(0.8, interpolation="nearest")

data_train = data.filter(pl.col("date") < split_date)
data_test = data.filter(pl.col("date") >= split_date)

X_train = data_train.select(factor_columns).to_numpy()
y_train = data_train["ret_excess"].to_numpy()
X_test = data_test.select(factor_columns).to_numpy()
y_test = data_test["ret_excess"].to_numpy()

# --- Build the four models --------------------------------------------------

# We fix each penalty by hand (for now at least). `alpha` is the penalty
# strength (lambda); `l1_ratio` is the Lasso/Ridge mix (rho).
models = {
    "OLS": LinearRegression(),
    "Lasso": Lasso(alpha=0.001, max_iter=10000),
    "Ridge": Ridge(alpha=1.0),
    "Elastic Net": ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000),
}

# --- Fit all four -----------------------------------------------------------


# StandardScaler demeans each factor and scales it to unit standard deviation.
# It learns those means and SDs from the training set only, then applies them to
# the test set (no leakage). Bundle scaling and the model into one Pipeline.
def fit_pipeline(model):
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", model),
        ]
    ).fit(X_train, y_train)


fitted = {name: fit_pipeline(model) for name, model in models.items()}


# count how many factors each model actually uses
def count_factors(pipeline):
    coefficients = pipeline.named_steps["regressor"].coef_
    return int(np.sum(np.abs(coefficients) > 1e-8))


factors_used = pl.DataFrame(
    {
        "model": list(fitted.keys()),
        "n_factors": [count_factors(p) for p in fitted.values()],
    }
)
print(factors_used)

# --- Shrinkage vs selection: coefficient paths ------------------------------

# Crank lambda up and down on the training data and watch each factor's
# coefficient move.
X_train_scaled = StandardScaler().fit_transform(X_train)
penalties = np.logspace(-4, -1, 25)


# each penalty -> one tidy frame of every factor's Lasso and Ridge coefficient
def coefficients_at(penalty):
    lasso = Lasso(alpha=penalty, max_iter=5000).fit(X_train_scaled, y_train)
    ridge = Ridge(alpha=penalty * len(y_train)).fit(X_train_scaled, y_train)
    return (
        pl.DataFrame(
            {"factor": factor_columns, "Lasso": lasso.coef_, "Ridge": ridge.coef_}
        )
        .unpivot(index="factor", variable_name="model", value_name="coefficient")
        .with_columns(penalty=pl.lit(penalty))
    )


coefficient_paths = pl.concat([coefficients_at(a) for a in penalties])

fig_coefficient_paths = (
    ggplot(coefficient_paths, aes(x="penalty", y="coefficient", color="factor"))
    + geom_line()
    + facet_wrap("model", scales="free_x")
    + scale_x_log10()
    + labs(
        x="Penalty factor (lambda)",
        y="Coefficient",
        title="Lasso selects, Ridge shrinks",
    )
    + theme_minimal()
    + theme(legend_position="none", axis_title=element_text(size=12, weight="bold"))
)
fig_coefficient_paths.save("figures/coefficient_paths.png", width=8, height=6, dpi=300)

# --- The overfitting U-curve ------------------------------------------------

# Sweep lambda for the Lasso and track two errors -- training MSE and held-out
# test MSPE -- to see the bias-variance trade-off directly.
scaler_uc = StandardScaler().fit(X_train)  # learn scaling on train only
X_train_uc = scaler_uc.transform(X_train)
X_test_uc = scaler_uc.transform(X_test)

alphas = np.logspace(-4, -1.7, 25)


# each penalty -> one row of training MSE and held-out test MSPE
def errors_at(penalty):
    fit = Lasso(alpha=penalty, max_iter=10000).fit(X_train_uc, y_train)
    return pl.DataFrame(
        {
            "penalty": penalty,
            "Training MSE": mean_squared_error(y_train, fit.predict(X_train_uc)),
            "Test MSPE": mean_squared_error(y_test, fit.predict(X_test_uc)),
        }
    ).unpivot(index="penalty", variable_name="sample", value_name="error")


error_paths = pl.concat([errors_at(a) for a in alphas])

fig_overfitting_ucurve = (
    ggplot(error_paths, aes(x="penalty", y="error", color="sample"))
    + geom_line(size=1.2)
    + scale_x_log10()
    + scale_color_manual(values={"Training MSE": "#add8e6", "Test MSPE": "#F08A20"})
    + labs(
        x="Penalty factor (lambda)",
        y="Mean squared error",
        color="",
        title="Training error always falls; test error is U-shaped",
    )
    + theme_minimal()
    + theme(axis_title=element_text(size=12, weight="bold"))
)
fig_overfitting_ucurve.save(
    "figures/overfitting_ucurve.png", width=8, height=6, dpi=300
)

# --- Scoring the models out of sample ---------------------------------------

# The mean squared prediction error (MSPE) is the average squared gap between
# predicted and realized excess returns on the held-out test set. The
# out-of-sample R^2 benchmarks each model against the naive "predict the
# historical average" forecast: > 0 beats the benchmark, < 0 is worse than
# ignoring every factor.
benchmark = y_train.mean()  # naive forecast: the average training excess return
ss_benchmark = float(np.sum((y_test - benchmark) ** 2))

results = pl.DataFrame(
    [
        {
            "model": name,
            "train_mse": mean_squared_error(y_train, pipeline.predict(X_train)),
            "mspe": mean_squared_error(y_test, pipeline.predict(X_test)),
            "r2_os": 1
            - float(np.sum((y_test - pipeline.predict(X_test)) ** 2)) / ss_benchmark,
            "n_factors": int(
                np.sum(np.abs(pipeline.named_steps["regressor"].coef_) > 1e-8)
            ),
        }
        for name, pipeline in fitted.items()
    ]
)
print(results)

# --- Rank the models --------------------------------------------------------

results_plot = results.with_columns(
    model=pl.col("model").cast(pl.Enum(["OLS", "Ridge", "Lasso", "Elastic Net"])),
    label=pl.col("n_factors").cast(pl.String) + pl.lit(" factors"),
)

fig_r2_os_ranking = (
    ggplot(results_plot, aes(x="model", y="r2_os", fill="model"))
    + geom_col()
    + geom_hline(yintercept=0, linetype="dashed", color="#808080")
    + geom_text(aes(label="label"), nudge_y=0.012, size=9)
    + scale_fill_manual(values=["#add8e6", "#add8e6", "#F08A20", "#6aa84f"])
    + labs(
        x="",
        y="Out-of-sample R²",
        title="Same out-of-sample fit — Lasso & Elastic Net use far fewer factors",
    )
    + theme_minimal()
    + theme(legend_position="none", axis_title=element_text(size=12, weight="bold"))
)
fig_r2_os_ranking.save("figures/r2_os_ranking.png", width=8, height=6, dpi=300)

# --- Which factors span the SDF? --------------------------------------------

# The surviving Lasso coefficients are the factors that earned their place in
# the SDF -- here the 15 largest out of the 266 candidates.
lasso_coefficients = (
    pl.DataFrame(
        {
            "factor": factor_columns,
            "coefficient": fitted["Lasso"].named_steps["regressor"].coef_,
        }
    )
    .filter(pl.col("coefficient").abs() > 1e-8)
    .with_columns(
        abs_coef=pl.col("coefficient").abs(),
        direction=pl.when(pl.col("coefficient") > 0)
        .then(pl.lit("positive"))
        .otherwise(pl.lit("negative")),
    )
    .sort("abs_coef", descending=True)
    .head(15)
    .sort("coefficient")
)

fig_lasso_factors = (
    ggplot(
        lasso_coefficients,
        aes(x="reorder(factor, coefficient)", y="coefficient", fill="direction"),
    )
    + geom_col()
    + coord_flip()
    + scale_fill_manual(values={"positive": "#6aa84f", "negative": "#F08A20"})
    + labs(
        x="",
        y="Lasso coefficient (standardized)",
        title="Top factors Lasso keeps in the SDF",
    )
    + theme_minimal()
    + theme(legend_position="none", axis_text=element_text(size=8))
)
fig_lasso_factors.save("figures/lasso_factors.png", width=8, height=6, dpi=300)

# --- Tuning lambda and rho with walk-forward CV -----------------------------

# The honest upgrade: let walk-forward cross-validation choose lambda and rho --
# every choice made inside the training window, the test set still locked away.
pipeline_enet = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("regressor", ElasticNet(max_iter=10000)),
    ]
)

# candidate penalties: 10 strengths (alpha = lambda) x 3 mixes (l1_ratio = rho)
param_grid = {
    "regressor__alpha": np.logspace(-4, -1, 10),
    "regressor__l1_ratio": [0.1, 0.5, 0.9],
}

# TimeSeriesSplit = the expanding window from the walk-forward slide; the panel
# is sorted by date, so every validation fold lies after its training months
tuned_enet = GridSearchCV(
    pipeline_enet,
    param_grid,
    cv=TimeSeriesSplit(n_splits=5),
    scoring="r2",
    n_jobs=-1,
)
tuned_enet.fit(X_train, y_train)
print(tuned_enet.best_params_)

# --- The validation curve & the one-SE rule ---------------------------------

# Average the five validation-fold errors per candidate lambda (at the winning
# rho). The one-standard-error rule picks the largest lambda still within one SE
# of the minimum.
best_l1_ratio = tuned_enet.best_params_["regressor__l1_ratio"]

cv_errors = pl.DataFrame(
    {
        "alpha": np.asarray(
            tuned_enet.cv_results_["param_regressor__alpha"], dtype=float
        ),
        "l1_ratio": np.asarray(
            tuned_enet.cv_results_["param_regressor__l1_ratio"], dtype=float
        ),
        "mse": -tuned_enet.cv_results_["mean_test_score"],
        "se": tuned_enet.cv_results_["std_test_score"] / np.sqrt(5),
    }
).filter(pl.col("l1_ratio") == best_l1_ratio)

# one-SE rule: the LARGEST lambda within one SE of the lowest validation error
one_se_threshold = (
    cv_errors.filter(pl.col("mse") == pl.col("mse").min())
    .select(pl.col("mse") + pl.col("se"))
    .item()
)
alpha_one_se = cv_errors.filter(pl.col("mse") <= one_se_threshold)["alpha"].max()

alpha_best = tuned_enet.best_params_["regressor__alpha"]

fig_validation_curve = (
    ggplot(cv_errors, aes(x="alpha", y="mse"))
    + geom_errorbar(aes(ymin="mse - se", ymax="mse + se"), width=0.1, color="#808080")
    + geom_line(color="#add8e6", size=1)
    + geom_point(color="#F08A20", size=2)
    + geom_hline(yintercept=one_se_threshold, linetype="dashed", color="#808080")
    + geom_vline(xintercept=alpha_best, linetype="dotted", color="#F08A20", size=1)
    + geom_vline(xintercept=alpha_one_se, linetype="dotted", color="#6aa84f", size=1)
    + scale_x_log10()
    + labs(
        x="Penalty factor (lambda)",
        y="Mean validation MSE",
        title="CV-best (orange) vs the one-standard-error pick (green)",
    )
    + theme_minimal()
    + theme(axis_title=element_text(size=12, weight="bold"))
)
fig_validation_curve.save("figures/validation_curve.png", width=8, height=6, dpi=300)

# --- Does tuning beat hand-picking? -----------------------------------------

# Refit at the one-SE lambda, then score all three on the single, final test pass.
enet_one_se = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "regressor",
            ElasticNet(alpha=alpha_one_se, l1_ratio=best_l1_ratio, max_iter=10000),
        ),
    ]
).fit(X_train, y_train)


def score_out_of_sample(name, pipeline):
    predictions = pipeline.predict(X_test)
    return {
        "model": name,
        "mspe": mean_squared_error(y_test, predictions),
        "r2_os": 1 - float(np.sum((y_test - predictions) ** 2)) / ss_benchmark,
        "n_factors": int(
            np.sum(np.abs(pipeline.named_steps["regressor"].coef_) > 1e-8)
        ),
    }


comparison_tuning = pl.DataFrame(
    [
        score_out_of_sample("Hand-picked (alpha=0.001)", fitted["Elastic Net"]),
        score_out_of_sample("CV-best", tuned_enet.best_estimator_),
        score_out_of_sample("One-SE rule", enet_one_se),
    ]
)
print(comparison_tuning)
