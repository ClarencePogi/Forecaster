import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecasting.engine import run_forecast

st.set_page_config(page_title="Forecaster", page_icon="📈", layout="wide")

st.title("📈 Forecaster — Time-Series Forecasting")
st.markdown("Upload historical data, configure your LSTM parameters, and generate multi-step projections.")

# --- Sidebar: Data Upload & Configuration ---
with st.sidebar:
    st.header("1. Data Source")
    uploaded_file = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx"])

    df = None
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

    if df is not None:
        st.header("2. Column Mapping")
        columns = list(df.columns)
        date_col = st.selectbox("Date Column", options=[None] + columns, index=1 if len(columns) > 0 else 0)
        numeric_candidates = [c for c in columns if c != date_col]
        target_col = st.selectbox("Target Column to Predict", options=numeric_candidates)
        extra_cols = st.multiselect(
            "Extra Feature Columns (Optional)",
            options=[c for c in numeric_candidates if c != target_col],
        )

        st.header("3. Model Settings")
        lookback = st.slider("Lookback Window (Past Steps)", min_value=5, max_value=104, value=26)
        horizon = st.slider("Forecast Horizon (Future Steps)", min_value=1, max_value=52, value=12)
        epochs = st.number_input("Training Epochs", min_value=10, max_value=300, value=50, step=10)

        run_btn = st.button("🚀 Run Forecast", type="primary", use_container_width=True)
    else:
        run_btn = False

# --- Main Workspace ---
if df is None:
    st.info("👈 Upload a CSV or Excel file in the sidebar to get started.")
else:
    with st.expander("Preview Uploaded Data", expanded=False):
        st.dataframe(df.tail(20), use_container_width=True)

    if run_btn:
        with st.spinner("Training LSTM model and generating forecast..."):
            try:
                results = run_forecast(
                    df=df,
                    target_col=target_col,
                    date_col=date_col,
                    extra_cols=extra_cols,
                    lookback=lookback,
                    horizon=horizon,
                    epochs=int(epochs),
                )
                st.session_state["results"] = results
                st.session_state["target_col"] = target_col
            except ValueError as e:
                st.error(str(e))

    # --- Display Results ---
    # --- Display Results ---
    if "results" in st.session_state:
        res = st.session_state["results"]
        m = res["metrics"]
        t_col = st.session_state["target_col"]
        h_df = res["holdout_df"]
        f_df = res["forecast_df"]

        st.subheader("Model Performance")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Holdout Accuracy (Last Cut)", f"{m['holdout_accuracy']:.2f}%", f"MAPE: {m['holdout_mape']:.2f}%")
        c2.metric("Test Split Accuracy", f"{m['accuracy']:.2f}%", f"MAPE: {m['mape']:.2f}%")
        c3.metric("Directional Accuracy", f"{m['directional_accuracy']:.2f}%")
        c4.metric("RMSE", f"{m['rmse']:.4f}")

        # Interactive Plotly Chart
        st.subheader("Training Data vs. Held-Out Real & Predicted Values")
        fig = go.Figure()

        # 1. Training history (before the cut)
        fig.add_trace(go.Scatter(
            x=res["train_dates"],
            y=res["train_series"],
            mode="lines",
            name="Training Data",
            line=dict(color="#4a90d9"),
        ))

        # Connect the last training point to the start of the holdout window for visual continuity
        last_train_x = res["train_dates"].iloc[-1] if hasattr(res["train_dates"], "iloc") else res["train_dates"][-1]
        last_train_y = res["train_series"][-1]

        # 2. Held-out real values (the cut portion)
        fig.add_trace(go.Scatter(
            x=[last_train_x, *h_df["Date"]],
            y=[last_train_y, *h_df[f"Actual_{t_col}"]],
            mode="lines+markers",
            name=f"Real Values (Last {len(h_df)} Cut)",
            line=dict(color="#f39c12", width=2.5),
        ))

        # 3. Model's prediction on that exact held-out window
        fig.add_trace(go.Scatter(
            x=[last_train_x, *h_df["Date"]],
            y=[last_train_y, *h_df[f"Predicted_{t_col}"]],
            mode="lines+markers",
            name=f"Predicted (Holdout {len(h_df)})",
            line=dict(color="#8e44ad", dash="dash", width=2.5),
        ))

        # 4. Future forecast beyond the real dataset
        last_real_x = h_df["Date"].iloc[-1]
        last_real_y = h_df[f"Actual_{t_col}"].iloc[-1]
        fig.add_trace(go.Scatter(
            x=[last_real_x, *f_df["Date"]],
            y=[last_real_y, *f_df[f"Predicted_{t_col}"]],
            mode="lines+markers",
            name=f"Future Forecast (+{len(f_df)})",
            line=dict(color="#27ae60", dash="dot", width=2.5),
        ))

        # Vertical marker showing where the cut happened
        fig.add_vline(x=last_train_x, line_width=1.5, line_dash="dot", line_color="gray")

        fig.update_layout(
            xaxis_title="Date" if res["train_dates"] is not None else "Time Step",
            yaxis_title=t_col,
            hovermode="x unified",
            height=480,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Side-by-side comparison tabs: Holdout Real vs Predicted & Future Forecast
        tab_holdout, tab_future = st.tabs(["📊 Real vs. Predicted (Holdout Window)", "🔮 Future Forecast & Export"])

        with tab_holdout:
            st.caption("Comparison of the held-out real values against what the model predicted for those exact dates:")
            comp_df = h_df.copy()
            comp_df["Difference"] = comp_df[f"Predicted_{t_col}"] - comp_df[f"Actual_{t_col}"]
            st.dataframe(comp_df, use_container_width=True)

        with tab_future:
            col_table, col_dl = st.columns([3, 1])
            with col_table:
                st.dataframe(f_df, use_container_width=True)
            with col_dl:
                csv_bytes = f_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Download Forecast CSV",
                    data=csv_bytes,
                    file_name="forecast_results.csv",
                    mime="text/csv",
                    use_container_width=True,
                )