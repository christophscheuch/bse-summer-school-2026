# BSE Summer School: Foundations of Reproducible Research

This summer school is designed for early-stage PhD students and recent graduates who want to build a solid foundation in transparent, reproducible, and scalable empirical research. Participants will learn modern workflows in Python that can be applied across disciplines, with a focus on applications in empirical asset pricing—the most influential area of financial economics.

Combining lectures with hands-on tutorials, the course guides students through the entire research pipeline: structuring projects for long-term reproducibility, managing and cleaning financial data, implementing econometric models, and evaluating the implications of preprocessing and methodological choices.

The program emphasizes principles and practices that help young researchers establish good habits early in their careers. It begins with core data, coding, and workflow skills before advancing to techniques such as methodological variation and machine learning methods, directly relevant to asset pricing and applied finance.

This repository contains the full code pipeline of the examples from the summer school. All raw and analysis data are downloaded and prepared on the fly. The following `crsp_monthly.parquet` and `compustat.parquet` datasets are **synthetic**: they share the *structure* of CRSP/Compustat data — the same columns, schema, and rough statistical shape — but the values are simulated, not actual CRSP or Compustat records. The `beta_monthly.parquet` is derviced from the synthetic `crsp_monthly.parquet`.

## Instructions for replicators

1. Download repository.
2. Open folder in Positron.
3. Run `uv sync` in the terminal to install all dependencies.
4. Run `uv run main.py` to download missing raw data and generate results. 
