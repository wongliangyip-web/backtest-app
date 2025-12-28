import numpy as np
import pandas as pd

def calculate_metrics(returns, risk_free_rate=0.0, periods_per_year=365*24):
    """
    Calculate performance metrics using Arithmetic logic to match reference.
    
    Args:
        returns (pd.Series): Series of PnL/returns per bar. SHOULD NOT CONTAIN/FILL INITIAL NaNs WITH 0.
        risk_free_rate (float): Annualized risk-free rate.
        periods_per_year (int): Annualization factor.
    
    Returns:
        dict: Dictionary of metrics.
    """
    # Filter NaNs or Infs just in case (User does dropna)
    valid_returns = returns.dropna()
    
    if len(valid_returns) < 2 or valid_returns.std() == 0:
        return {
            'Sharpe': 0.0,
            'Calmar': 0.0,
            'MaxDrawdown': 0.0,
            'AnnualReturn': 0.0,
            'Trades': 0
        }

    # Annual Return (Arithmetic Mean)
    # User Reference: round(valid_pnl.mean() * self.annualizationFactor, 3)
    mean_return = valid_returns.mean()
    annual_return = mean_return * periods_per_year

    # Sharpe Ratio
    # User Reference: round(valid_pnl.mean() / valid_pnl.std() * np.sqrt(self.annualizationFactor), 3)
    std_return = valid_returns.std()
    if std_return == 0:
        sharpe = 0.0
    else:
        sharpe = (mean_return / std_return) * np.sqrt(periods_per_year)

    # Max Drawdown (Arithmetic Cumulative)
    # User Reference: df['cumu'] = df['pnl'].cumsum(); df['dd'] = df['cumu'].cummax() - df['cumu']
    cumulative = valid_returns.cumsum()
    peak = cumulative.cummax()
    drawdown = peak - cumulative # Positive value representing distance from peak
    max_drawdown = drawdown.max() # User code: df['dd'].max(). 
    # Usually MDD is reported as negative or positive. User formula `cummax - cumu` is positive.
    # We will return the magnitude.

    # Calmar Ratio
    if max_drawdown == 0:
        calmar = 0.0
    else:
        calmar = annual_return / max_drawdown

    return {
        'Sharpe': sharpe,
        'Calmar': calmar,
        'MaxDrawdown': max_drawdown,
        'AnnualReturn': annual_return
    }
