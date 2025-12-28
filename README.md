# Crypto Backtesting App

A Streamlit-based application for backtesting and optimizing Z-score trading strategies on cryptocurrency data.

## Features

- **File Filtering**: Filter CSV files based on performance metrics (Sharpe, Calmar).
- **Backtesting**: Run Z-score strategies with customizable Moving Average and Threshold parameters.
- **Optimization**: Visualize performance across parameter grids using heatmaps.
- **Interactive Analysis**: Drill down into specific parameter sets to view equity curves and drawdowns.

## Setup

1.  Create and activate a virtual environment:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2.  Run the app:
    ```bash
    streamlit run app.py
    ```

## Data Format

The app expects CSV files with the following columns:
- `t`: Timestamp (Unix timestamp or datetime string)
- `v` or `value`: Data value (e.g., funding rate, aggregated metric). NOTE: The app automatically normalizes `value` to `v`.
- `price`: Asset price at the time.
- `human_time` (Optional): Readable timestamp. If missing, it will be generated from `t`.
