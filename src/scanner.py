import os
import pandas as pd
import numpy as np
from . import utils, backtest_engine

def process_file(file_info):
    """
    Worker function to process a single file.
    Args:
        file_info (dict): Contains 'path', 'filename', 'ma_range', 'th_range', 'params', 'targets'
    Returns:
        dict or None: Result dict if file matches targets, else None.
    """
    fpath = file_info['path']
    filename = file_info['filename']
    
    # Destructure optimization params
    ma_range = file_info['ma_range']
    th_range = file_info['th_range']
    params = file_info['params']
    targets = file_info['targets']
    
    # Load data
    try:
        df = utils.load_data(fpath)
    except Exception:
        return None
        
    if df is None:
        return None
        
    try:
        # Run Optimization
        res_grid = backtest_engine.run_optimization(
            df, 
            ma_range, 
            th_range, 
            fee=params['fee'], 
            slippage=params['slippage'], 
            funding_rate=params['funding'], 
            annual_factor=params['factor'], 
            momentum=params['momentum']
        )
        
        # Check conditions
        # Reverted to "ANY" logic: If ANY parameter set meets both criteria, include the file.
        passed = res_grid[
            (res_grid['Sharpe'] >= targets['sharpe']) & 
            (res_grid['Calmar'] >= targets['calmar'])
        ]
        
        if not passed.empty:
            # Return the best result from the PASSING set
            best_rec = passed.loc[passed['Sharpe'].idxmax()]
            
            return {
                'filename': filename,
                'Best_Sharpe': best_rec['Sharpe'],
                'Best_Calmar': best_rec['Calmar'],
                'Best_MA': best_rec['MA'],
                'Best_Threshold': best_rec['Threshold'],
                'AnnualReturn': best_rec['AnnualReturn']
            }
    except Exception as e:
        # In a real worker we might log this, but for now just silence or print
        # print(f"Error in {filename}: {e}") 
        pass
        
    return None
