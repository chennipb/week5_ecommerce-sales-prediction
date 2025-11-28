### `src/data_load.py`

"""
data_load.py
Load CSV into a time-indexed DataFrame and prepare for feature engineering.
"""

from typing import Optional
import pandas as pd
import os


def load_sales_csv(path: str,
                   date_col: str = "Date",
                   target_col: str = "Units_Sold",
                   freq: str = "D",
                   dayfirst: bool = True,
                   subset_filter: Optional[dict] = None) -> pd.DataFrame:
    """
    Load CSV, parse date column, sort, optionally filter rows, and reindex to full time range.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found")

    df = pd.read_csv(path)
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not in CSV columns: {df.columns.tolist()}")

    df[date_col] = pd.to_datetime(df[date_col], dayfirst=dayfirst, errors="coerce")
    if df[date_col].isnull().any():
        n_null = df[date_col].isnull().sum()
        print(f"Warning: {n_null} rows could not be parsed as dates and will be dropped.")
        df = df.dropna(subset=[date_col])

    df = df.sort_values(date_col).reset_index(drop=True)

    if subset_filter:
        for k, v in subset_filter.items():
            if k not in df.columns:
                raise ValueError(f"Filter column {k} not in data")
            df = df[df[k] == v]

    df = df.set_index(pd.DatetimeIndex(df[date_col]))

    # if multiple rows per index (e.g., multiple products per day), aggregate numeric by sum
    if df.index.duplicated().any():
        numeric = df.select_dtypes(include=["number"]).columns.tolist()
        non_numeric = [c for c in df.columns if c not in numeric]
        agg_dict = {c: "sum" for c in numeric}
        for c in non_numeric:
            agg_dict[c] = "first"
        df = df.groupby(df.index).agg(agg_dict)

    # reindex to continuous date range
    full_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq=freq)
    df = df.reindex(full_idx)

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in data columns: {df.columns.tolist()}")

    return df
