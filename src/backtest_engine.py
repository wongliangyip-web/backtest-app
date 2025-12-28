import numpy as np
import pandas as pd
from .metrics import calculate_metrics

def zscore_strategy(df, ma_window, z_threshold, momentum=True):
    """
    Vectorized Z-score strategy calculation.
    
    Args:
        df: DataFrame with 'v' and 'price'.
        ma_window: Rolling window for Z-score.
        z_threshold: Threshold for entry (long/short).
        momentum: If True, momentum strategy (Buy on high Z). 
                  If False, mean reversion (Sell on high Z).
    """
    # Create copy to avoid mutating original
    data = df.copy()
    
    # Calculate Z-Score of 'v'
    # Z = (Value - Mean) / Std
    roll = data['v'].rolling(window=ma_window)
    mean = roll.mean()
    std = roll.std()
    
    # Avoid division by zero
    # Safer Logic: If std is 0, we can't calculate Z-score. Treat as 0 (Neutral).
    data['zscore'] = (data['v'] - mean) / (std.replace(0, np.nan))
    data['zscore'] = data['zscore'].fillna(0)

    # Generate Signals
    # 1 = Long, -1 = Short, 0 = Neutral
    
    conditions = [
        (data['zscore'] > z_threshold),
        (data['zscore'] < -z_threshold)
    ]
    
    if momentum:
        # Momentum: High Z -> Buy, Low Z -> Sell
        choices = [1, -1] 
    else:
        # Mean Reversion: High Z -> Sell, Low Z -> Buy
        choices = [-1, 1] 
    
    data['signal'] = np.select(conditions, choices, default=0)
    
    # User Logic: Position is 0 when Z-score is within threshold (no holding)
    data['position'] = data['signal']
    
    return data

def run_backtest(df, ma_window, z_threshold, fee=0.0006, slippage=0.0, funding_rate=0.0, annual_factor=24*365, momentum=True):
    """
    Run backtest for a single parameter set.
    """
    data = zscore_strategy(df, ma_window, z_threshold, momentum=momentum)
    
    # Calculate Returns
    # Price returns
    data['price_return'] = data['price'].pct_change().fillna(0)
    
    # Strategy returns = position * price_return
    # Shift position by 1 because signal calculated at T is executed at T+1 (or T close) applied to T+1 returns
    data['strategy_return'] = data['position'].shift(1) * data['price_return']
    
    # Transaction Costs
    # Trades occur when position changes
    data['trade_occurred'] = data['position'].diff().abs() > 0
    # Cost = fee + slippage (simplified as % of notional)
    total_fee = fee + slippage
    data['costs'] = np.where(data['trade_occurred'], total_fee, 0)
    
    # Funding Costs
    # Position * Funding Rate
    # Rate is usually "per bar". 
    # If Rate is +ve: Long (1) pays (-ve effect), Short (-1) gets (+ve effect).
    # So: Effect = -1 * Position * Rate
    # Note: Shift position because funding is paid on the held position from prev bar? 
    # Usually funding is periodic. Let's assume paid on held position.
    data['funding_cost'] = data['position'].shift(1) * funding_rate
    
    # Net Return = Strategy - Transaction Costs - Funding Costs
    data['net_return'] = data['strategy_return'] - data['costs'] - data['funding_cost']
    # Do NOT fillna(0) here if we want to drop them for sharpe params like the user example.
    # The user example drops NaNs from 'pnl' before calc.
    # 'strategy_return' will be NaN for the first 'ma_window' rows roughly (due to zscore) + 1 shift.
    
    # Calculate Metrics on valid data only
    metrics_result = calculate_metrics(data['net_return'].dropna(), periods_per_year=annual_factor)
    
    # Add trade count
    metrics_result['Trades'] = data['trade_occurred'].sum()
    
    # Equity Curve
    # User uses Arithmetic Cumulative Sum for equity/drawdown logic in the provided snippet:
    # df['cumu'] = df['pnl'].cumsum()
    data['cumulative_return'] = data['net_return'].fillna(0).cumsum()
    
    # Buy Hold (Arithmetic for comparison?)
    # User: df['bnh_pnl'] = df['chg']; df.loc[:window-1] = 0; cumsum
    data['buy_hold_return'] = data['price_return'].fillna(0).cumsum()
    
    return metrics_result, data

def run_optimization(df, ma_range, threshold_range, fee=0.0000, slippage=0.0, funding_rate=0.0, annual_factor=24*365, momentum=True):
    """
    Grid search optimization.
    
    Args:
        ma_range: list of integers
        threshold_range: list of floats
        momentum: bool, True for momentum, False for mean reversion
        slippage: float, Slippage per trade
        funding_rate: float, Funding rate per bar
        
    Returns:
        pd.DataFrame: Results of all combinations.
    """
    results = []
    
    # Basic progress tracking could be added here if needed
    for ma in ma_range:
        for thresh in threshold_range:
            metrics, _ = run_backtest(df, ma, thresh, fee=fee, slippage=slippage, funding_rate=funding_rate, annual_factor=annual_factor, momentum=momentum)
            rec = {
                'MA': ma,
                'Threshold': thresh,
                **metrics
            }
            results.append(rec)
            
    return pd.DataFrame(results)
