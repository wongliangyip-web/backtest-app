import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from src import utils, backtest_engine

def display_backtest_results(metrics, d_single):
    """
    Helper to display backtest charts and metrics in Streamlit.
    Expected to be called within a st.container or tab context.
    """
    st.write("### Performance Metrics")
    st.json(metrics)
    
    # Plot Equity Curve
    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(x=d_single['human_time'], y=d_single['cumulative_return'], name="Strategy", line=dict(color='green')))
    fig_eq.add_trace(go.Scatter(x=d_single['human_time'], y=d_single['buy_hold_return'], name="Buy & Hold", line=dict(color='gray', dash='dash')))
    fig_eq.update_layout(title="Cumulative Returns", yaxis_title="Return (1.0 = Breakeven)")
    st.plotly_chart(fig_eq, use_container_width=True)
    
    # Plot Price with Trade Markers
    d_single['pos_diff'] = d_single['position'].diff().fillna(0)
    
    # Identify 4 types of executions
    long_entries = d_single[(d_single['pos_diff'] > 0) & (d_single['position'] == 1)]
    short_entries = d_single[(d_single['pos_diff'] < 0) & (d_single['position'] == -1)]
    long_closes = d_single[(d_single['pos_diff'] < 0) & (d_single['position'] == 0)]
    short_covers = d_single[(d_single['pos_diff'] > 0) & (d_single['position'] == 0)]
    
    fig_price = go.Figure()
    # Price Line
    fig_price.add_trace(go.Scatter(x=d_single['human_time'], y=d_single['price'], name="Price", line=dict(color='blue')))
    
    # Markers
    fig_price.add_trace(go.Scatter(x=long_entries['human_time'], y=long_entries['price'], mode='markers', name='Long Entry', marker=dict(symbol='triangle-up', color='green', size=12)))
    fig_price.add_trace(go.Scatter(x=short_entries['human_time'], y=short_entries['price'], mode='markers', name='Short Entry', marker=dict(symbol='triangle-down', color='red', size=12)))
    fig_price.add_trace(go.Scatter(x=long_closes['human_time'], y=long_closes['price'], mode='markers', name='Long Close', marker=dict(symbol='circle', color='orange', size=10)))
    fig_price.add_trace(go.Scatter(x=short_covers['human_time'], y=short_covers['price'], mode='markers', name='Short Cover', marker=dict(symbol='circle', color='lime', size=10)))
    
    fig_price.update_layout(title="Price & Executions", yaxis_title="Price")
    st.plotly_chart(fig_price, use_container_width=True)
    
    # Plot Drawdown
    cum = (1 + d_single['net_return']).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    
    fig_dd = px.area(x=d_single['human_time'], y=dd, title="Drawdown")
    fig_dd.update_traces(line_color='red')
    st.plotly_chart(fig_dd, use_container_width=True)

st.set_page_config(page_title="Crypto Backtester", layout="wide")

st.title("Crypto Z-Score Backtester")

# Sidebar for global settings (removed)
# st.sidebar.header("Configuration")
DEFAULT_DATA_PATH = os.getcwd() + "/data"

# Tabs
tab1, tab2, tab3 = st.tabs(["📂 File Filtering", "📈 Backtest & Optimize", "⏩ Walk Forward Analysis"])

# --- TAB 1: Filtering ---
with tab1:
    st.header("Filter CSV Files")

    # Input Local Path
    local_path = st.text_input("Input Local Path", value=DEFAULT_DATA_PATH, key="filter_local_path")
    
    # --- Strategy Parameters for Filtering ---
    with st.expander("Filtering Strategy Parameters", expanded=True):
        c1, c2, c3 = st.columns(3)
        # MA Range
        f_ma_start = c1.number_input("Filter MA Start", 24, 500, 24)
        f_ma_end = c1.number_input("Filter MA End", 24, 500, 192)
        f_ma_step = c1.number_input("Filter MA Step", 1, 100, 24)
        
        # Threshold Range
        f_th_start = c2.number_input("Filter Thresh Start", 0.0, 5.0, 0.0)
        f_th_end = c2.number_input("Filter Thresh End", 0.0, 5.0, 2.0)
        f_th_step = c2.number_input("Filter Thresh Step", 0.1, 1.0, 0.25)
        
        # Fees
        f_fee = c3.number_input("Filter Fee (%)", 0.0, 1.0, 0.06, step=0.0001, format="%.4f") / 100
        f_slippage = c3.number_input("Filter Slippage (%)", 0.0, 5.0, 0.0, step=0.0001, format="%.4f") / 100
        f_funding = c3.number_input("Filter Funding/Bar (%)", -5.0, 5.0, 0.0, step=0.0001, format="%.4f") / 100
        f_factor = c3.number_input("Filter Annual Factor", value=24*365)
        
        # Momentum
        f_momentum_mode = st.checkbox("Momentum Strategy (Buy High / Sell Low)", key="filter_momentum")

    # --- Targets ---
    st.subheader("Target Metrics")
    t_c1, t_c2 = st.columns(2)
    target_sharpe = t_c1.number_input("Min Target Sharpe", value=1.5)
    target_calmar = t_c2.number_input("Min Target Calmar", value=2.0)
    
    if st.button("Scan Directory"):
        if not os.path.exists(local_path):
            st.error(f"Directory not found: {local_path}")
        else:
            files = utils.get_csv_files(local_path)
            st.info(f"Found {len(files)} CSV files. Scanning with Optimization (Using Multi-Core)...")
            
            results = []
            progress_bar = st.progress(0)
            
            # Prepare ranges and params
            f_ma_range = np.arange(f_ma_start, f_ma_end + 1, f_ma_step, dtype=int)
            f_th_range = np.round(np.arange(f_th_start, f_th_end + 0.01, f_th_step), 2)
            
            # Pack arguments for workers
            # We pack it into a list of dicts to pass to the map function (or submit)
            opt_params = {
                'fee': f_fee,
                'slippage': f_slippage,
                'funding': f_funding,
                'factor': f_factor,
                'momentum': f_momentum_mode
            }
            target_metrics = {
                'sharpe': target_sharpe,
                'calmar': target_calmar
            }
            
            tasks = []
            for f in files:
                tasks.append({
                    'path': os.path.join(local_path, f),
                    'filename': f,
                    'ma_range': f_ma_range,
                    'th_range': f_th_range,
                    'params': opt_params,
                    'targets': target_metrics
                })
            
            # Execute in parallel
            import concurrent.futures
            from src import scanner
            
            # Using ProcessPoolExecutor
            # Note: streamlit run app.py usually handles MP okay, but might need care with some objects.
            # Passing simple dicts is safe.
            
            with concurrent.futures.ProcessPoolExecutor() as executor:
                # Submit all tasks
                futures = {executor.submit(scanner.process_file, task): task for task in tasks}
                
                completed_count = 0
                for future in concurrent.futures.as_completed(futures):
                    res = future.result()
                    if res:
                        results.append(res)
                    
                    completed_count += 1
                    progress_bar.progress(completed_count / len(files))
                
            if results:
                res_df = pd.DataFrame(results)
                st.success(f"Matched {len(results)} files meeting criteria (Sharpe >= {target_sharpe} & Calmar >= {target_calmar})")
                st.dataframe(res_df)
            else:
                st.warning("No files found that meet the target criteria.")

# --- TAB 2: Backtest ---
with tab2:
    st.header("Backtest & Optimization")
    
    # Input Local Path
    local_path = st.text_input("Input Local Path", value=DEFAULT_DATA_PATH, key="bt_local_path")
    
    # File Selection
    if os.path.exists(local_path):
        files = utils.get_csv_files(local_path)
        
        # Search/Filter Input
        file_search = st.text_input("Search/Filter Filename", "", key="bt_file_search")
        if file_search:
            files = [f for f in files if file_search.lower() in f.lower()]
            
        selected_file = st.selectbox("Select File", files)
    else:
        st.error(f"Path not found: {local_path}")
        selected_file = None

    if selected_file:
        fpath = os.path.join(local_path, selected_file)
        df_bt = utils.load_data(fpath)
        
        if df_bt is not None:
            # Inputs
            with st.expander("Strategy Parameters", expanded=True):
                c1, c2, c3 = st.columns(3)
                # MA Range
                ma_start = c1.number_input("MA Start", 24, 500, 24)
                ma_end = c1.number_input("MA End", 24, 500, 192)
                ma_step = c1.number_input("MA Step", 1, 100, 24)
                
                # Threshold Range
                th_start = c2.number_input("Thresh Start", 0.0, 5.0, 0.0)
                th_end = c2.number_input("Thresh End", 0.0, 5.0, 2.0)
                th_step = c2.number_input("Thresh Step", 0.1, 1.0, 0.25)
                
                # Fees
                fee = c3.number_input("Fee (%)", 0.0, 1.0, 0.00, step=0.0001, format="%.4f") / 100
                slippage = c3.number_input("Slippage (%)", 0.0, 5.0, 0.0, step=0.0001, format="%.4f") / 100
                funding = c3.number_input("Funding/Bar (%)", -5.0, 5.0, 0.0, step=0.0001, format="%.4f") / 100
                factor = c3.number_input("Annual Factor", value=24*365) # Hourly default
                
            # Momentum Mode
                momentum_mode = st.checkbox("Momentum Strategy (Buy High / Sell Low)", value=True)

            if st.button("Run Optimization"):
                ma_range = np.arange(ma_start, ma_end + 1, ma_step, dtype=int)
                # Round to avoid float errors
                th_range = np.round(np.arange(th_start, th_end + 0.01, th_step), 2)
                
                with st.spinner("Running grid search..."):
                    res_grid = backtest_engine.run_optimization(
                        df_bt, ma_range, th_range, fee=fee, slippage=slippage, funding_rate=funding, annual_factor=factor, momentum=momentum_mode
                    )
                st.session_state['opt_results'] = res_grid
                st.session_state['opt_params'] = {
                    'fee': fee, 'slippage': slippage, 'funding': funding, 
                    'factor': factor, 'momentum': momentum_mode,
                    'ma_range': ma_range, 'th_range': th_range
                }
                
                st.success("Optimization Complete!")
            
            if 'opt_results' in st.session_state:
                res_grid = st.session_state['opt_results']
                opt_params = st.session_state.get('opt_params', {})
                
                # Retrieve ranges from saved state to ensure consistency
                # Fallback to empty list or current inputs if missing (shouldn't happen if flow is correct)
                saved_ma_range = opt_params.get('ma_range', [])
                saved_th_range = opt_params.get('th_range', [])
                
                # Heatmaps
                st.subheader("Performance Heatmaps")
                
                metrics_to_plot = ['Sharpe', 'Calmar', 'Trades', 'MaxDrawdown', 'AnnualReturn']
                
                # Layout: Tabs for heatmaps to save space? Or just grid?
                # User said: "all of these will be displayed in heatmap... displayed together in a page"
                
                # Let's do 2 columns
                cols = st.columns(2)
                for i, metric in enumerate(metrics_to_plot):
                    with cols[i % 2]:
                        pivot = res_grid.pivot(index='MA', columns='Threshold', values=metric)
                        # sort index/cols just in case
                        pivot = pivot.sort_index(ascending=False).sort_index(axis=1) # descending Y for heatmap convention usually? Or standard.
                        # Actually standard generic matrix is 0,0 top left.
                        # Plotly imshow with DF: index is Y (bottom to top usually unless reversed), cols is X.
                        # Let's keep default sort but ensure axes are categorical to show all ticks if reasonable
                        
                        fig = px.imshow(
                            pivot, 
                            text_auto=".2f", 
                            aspect="auto",
                            title=f"{metric} Heatmap",
                            color_continuous_scale="Blues",
                            x=pivot.columns,
                            y=pivot.index
                        )
                        # Force axes to match the discrete steps
                        fig.update_xaxes(type='category')
                        fig.update_yaxes(type='category')
                        st.plotly_chart(fig, use_container_width=True)
                
                st.subheader("Results Data")
                st.dataframe(res_grid)
                
                # --- Drill Down ---
                st.divider()
                st.header("Drill Down Inspection")
                st.info("Select parameters below to view detailed curve.")
                
                c_sel1, c_sel2 = st.columns(2)
                # find best sharpe params
                best_idx = res_grid['Sharpe'].idxmax()
                best_ma = res_grid.loc[best_idx, 'MA']
                best_th = res_grid.loc[best_idx, 'Threshold']
                
                # Use saved ranges for the selectbox to prevent index errors
                sel_ma = c_sel1.selectbox("Select MA", saved_ma_range, index=list(saved_ma_range).index(best_ma) if best_ma in saved_ma_range else 0)
                sel_th = c_sel2.selectbox("Select Threshold", saved_th_range, index=list(saved_th_range).index(best_th) if best_th in saved_th_range else 0)
                
                # Run single backtest
                # Use params from session state to match heatmap context exactly
                m_single, d_single = backtest_engine.run_backtest(
                    df_bt, sel_ma, sel_th, 
                    fee=opt_params.get('fee', 0.0006), 
                    slippage=opt_params.get('slippage', 0.0), 
                    funding_rate=opt_params.get('funding', 0.0), 
                    annual_factor=opt_params.get('factor', 24*365), 
                    momentum=opt_params.get('momentum', True)
                )


                
                st.write(f"**Metrics for MA={sel_ma}, Th={sel_th}:**")
                display_backtest_results(m_single, d_single)


# --- TAB 3: Walk Forward Analysis ---
with tab3:
    st.header("Walk Forward Analysis (Single Backtest)")
    st.info("Run a specific backtest on a file without full optimization grid search.")
    
    # 1. File Selection
    wf_local_path = st.text_input("Input Local Path", value=DEFAULT_DATA_PATH, key="wf_local_path")
    
    if os.path.exists(wf_local_path):
        wf_files = utils.get_csv_files(wf_local_path)
        
        # Search/Filter
        wf_search = st.text_input("Search/Filter Filename", "", key="wf_file_search")
        if wf_search:
            wf_files = [f for f in wf_files if wf_search.lower() in f.lower()]
            
        wf_selected_file = st.selectbox("Select File for Analysis", wf_files, key="wf_select_file")
    else:
        st.error(f"Path not found: {wf_local_path}")
        wf_selected_file = None
        
    # 2. Strategy Parameters (Single Values)
    if wf_selected_file:
        wf_fpath = os.path.join(wf_local_path, wf_selected_file)
        wf_df = utils.load_data(wf_fpath)
        
        if wf_df is not None:
            with st.expander("Analysis Parameters", expanded=True):
                c1, c2, c3 = st.columns(3)
                
                # Single MA
                wf_ma = c1.number_input("Moving Average (MA)", min_value=1, max_value=5000, value=24, step=1, key="wf_ma")
                
                # Single Threshold
                wf_th = c2.number_input("Z-Score Threshold", min_value=0.0, max_value=10.0, value=1.5, step=0.1, key="wf_th")
                
                # Costs
                wf_fee = c3.number_input("Fee (%)", 0.0, 1.0, 0.0006, step=0.0001, format="%.4f", key="wf_fee") / 100
                wf_slippage = c3.number_input("Slippage (%)", 0.0, 5.0, 0.0, step=0.0001, format="%.4f", key="wf_slippage") / 100
                wf_funding = c3.number_input("Funding/Bar (%)", -5.0, 5.0, 0.0, step=0.0001, format="%.4f", key="wf_funding") / 100
                wf_factor = c3.number_input("Annual Factor", value=24*365, key="wf_factor")
                
                # Momentum
                wf_momentum = st.checkbox("Momentum Strategy (Buy High / Sell Low)", value=True, key="wf_momentum")
                
            if st.button("Run Analysis", key="wf_run"):
                with st.spinner("Running backtest..."):
                    m_wf, d_wf = backtest_engine.run_backtest(
                        wf_df, wf_ma, wf_th, 
                        fee=wf_fee, slippage=wf_slippage, funding_rate=wf_funding,
                        annual_factor=wf_factor, momentum=wf_momentum
                    )
                
                st.success("Analysis Complete")
                display_backtest_results(m_wf, d_wf)

