import polars as pl
import io
import re
import zipfile
import tidyfinance as tf

from curl_cffi import requests

tf.set_backend("polars")

# --- Fama-French 5 factors ---
# Build the URL of the Fama-French 5 Factors (2x3) ZIP on Ken French's server
dataset = "F-F_Research_Data_5_Factors_2x3"
base_url = "http://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
url = f"{base_url}{dataset}_CSV.zip"

# One reproducible request replaces all the manual browser clicking
resp = requests.get(url)
resp.raise_for_status()

# Ken French ZIPs contain a single CSV; read it straight from memory
with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
    raw_text = zf.read(zf.namelist()[0]).decode("latin1")

# The file opens with documentation text; the data table is the longest block
table_text = max(raw_text.split("\r\n\r\n"), key=len)

# The header row starts at the first line beginning with a comma; label it "Date"
start = re.search(r"^\s*,", table_text, flags=re.M).start()
factors_ff5_monthly_raw = pl.read_csv(("Date" + table_text[start:]).encode("latin1"))

# Archive the raw download immediately — never edit, never re-download,
# to be cleaned in 02_tidy_data.py
factors_ff5_monthly_raw.write_csv("data/raw/factors_ff5_monthly.csv")

# Alternative: download tidy version directly via tidyfinance library

# --- Dow Jones Industrial Average prices ---
# Download already tidy stock returns for CAPM estimation
symbols = tf.download_data(
    domain="Index Constituents", index="Dow Jones Industrial Average"
)

prices_daily = tf.download_data(
    domain="Stock Prices",
    symbols=symbols["symbol"].to_list(),
    start_date="2000-01-01",
    end_date="2024-12-31",
)

prices_daily.write_parquet("data/raw/prices_daily.parquet")

# --- Factor-selection inputs: OSAP anomalies + industry portfolios ---
# predictors: 212 Open Source Asset Pricing anomaly portfolios
osap_monthly = tf.download_data("Open Source Asset Pricing")
osap_monthly.write_parquet("data/analysis/osap_monthly.parquet")

# test assets for factor selection: 49 Fama-French industry portfolios, to be
# cleaned in 02_tidy_data.py
industry_portfolios_monthly = tf.download_data(
    domain="Fama-French", dataset="49 Industry Portfolios"
)
industry_portfolios_monthly.write_parquet(
    "data/raw/industry_portfolios_monthly.parquet"
)

# --- Tidy Finance Factor library example ---
# Download full specification grid all asset growth
ag_monthly = tf.download_data(
    domain="Tidy Finance",
    dataset="factor_library",
    sorting_variable="ag",
    fill_all=True,
)

ag_monthly.write_parquet("data/analysis/ag_monthly.parquet")

# --- Tidy Finance Factor library all factors ---
factor_library_monthly = tf.download_data(
    domain="Tidy Finance", dataset="factor_library"
)
factor_library_monthly.write_parquet("data/analysis/factor_library_monthly.parquet")
