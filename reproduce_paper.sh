#!/usr/bin/env bash
# Reproduce every paper Table and Figure from the daily CSVs in data/.
# See README.md "Run" for what the pipeline generates.
#
# Prerequisite: data/{IEF,GSPC,GLD,BTC-USD}.csv. The pipeline auto-downloads
# any missing tickers via yfinance; the asset list is authoritative in
# config.yaml.
set -euo pipefail
cd "$(dirname "$0")"

# Full pipeline + all post-hoc analyses + paper-table autofill.
# Tees stdout/stderr (incl. joblib worker output) to outputs/run.log.
python run.py all
