#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Read a Parquet file and plot the values in the timestamp column.

Install (one-time):
  pip install pandas pyarrow matplotlib
# or
  pip install pandas fastparquet matplotlib
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# CONFIG — edit these
# =========================
# PARQUET_PATH = r"./example/pant_short_merged/data/chunk-000/file-000.parquet"
# PARQUET_PATH = r"./example/pant_long_merged/data/chunk-000/file-000.parquet"
PARQUET_PATH = r"./example/top_long_merged/data/chunk-000/file-000.parquet"
ENGINE = "pyarrow"                 # "pyarrow", "fastparquet", or None
TIMESTAMP_COLUMN = "timestamp"     # column to plot
PLOT_STYLE = "line"                # "line" or "scatter"
SAVE_PLOT = False                  # True => save PNG
OUT_PNG = r"./timestamp_plot.png"  # used if SAVE_PLOT=True

# Optional extra debug plot (timestamp step/delta between consecutive rows)
PLOT_DELTA = False
DELTA_OUT_PNG = r"./timestamp_delta_plot.png"


def main():
    p = Path(PARQUET_PATH)

    if not p.exists():
        raise FileNotFoundError(f"Parquet file not found: {p}")

    # Read parquet (all columns)
    df = pd.read_parquet(p, engine=ENGINE if ENGINE else None)

    print("=" * 80)
    print(f"Loaded: {p}")
    print(f"Shape: {df.shape} (rows, columns)")
    print("=" * 80)

    print("\nColumns:")
    for i, c in enumerate(df.columns, 1):
        print(f"{i:>3}. {c}")


    # Print one sample row
    if len(df) > 0:
        print("\nOne sample row (index 0):")
        print(df.iloc[20000])                 # pretty column-wise print
        # or as dict:
        # print(df.iloc[0].to_dict())
    else:
        print("\nDataFrame is empty.")


if __name__ == "__main__":
    main()