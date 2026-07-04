import subprocess
import sys

from pathlib import Path

folders = [
    "data",
    "data/raw",
    "data/analysis",
    "figures",
    "tables",
]

for folder in folders:
    Path(folder).mkdir(parents=True, exist_ok=True)


# the order IS the dependency chain
steps = [
    "01_download_raw_data.py",  # raw prices & factors -> data/raw
    "02_tidy_data.py",  # clean & reshape      -> data/analysis
    "03_estimate_betas.py",  # rolling betas
    "04_implement_portfolio_sorts.py",  # sorted portfolios
    "05_select_factors.py",  # the factor-zoo ML app
]

for step in steps:
    print(f"--- running {step} ---")
    subprocess.run([sys.executable, step], check=True)  # stop on first failure
