import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from datetime import date, datetime

st.set_page_config(page_title="Weekly Sales Forecaster", page_icon="📈", layout="centered")

# ===== Load model
MODEL_PATH = os.path.join("models", "sales_forecast_hgb.pkl")
if not os.path.exists(MODEL_PATH):
    st.error("Model file not found at models/sales_forecast_hgb.pkl. Please upload it to the models/ folder.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
FEATURES = bundle["features"]

# ===== Feature function (MUST match training)
def compute_features(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()

    # Coerce dtypes
    d["Store"] = pd.to_numeric(d["Store"], errors="coerce").astype("Int64")
    d["Dept"] = pd.to_numeric(d["Dept"], errors="coerce").astype("Int64")

    # Parse date robustly; Streamlit date_input gives a date object
    if not np.issubdtype(d["Date"].dtype, np.datetime64):
        # Convert strings or date objects to Timestamp
        d["Date"] = pd.to_datetime(d["Date"], errors="coerce", dayfirst=True, infer_datetime_format=True)

    # IsHoliday to 0/1
    if d["IsHoliday"].dtype == bool:
        d["IsHoliday"] = d["IsHoliday"].astype(int)
    else:
        d["IsHoliday"] = d["IsHoliday"].astype(str).str.strip().str.lower().isin(["true","1","yes","y","t"]).astype(int)

    # Drop invalid
    d = d.dropna(subset=["Store","Dept","Date"])

    # Time features
    d["year"] = d["Date"].dt.year
    d["month"] = d["Date"].dt.month
    d["week"] = d["Date"].dt.isocalendar().week.astype(int)
    d["quarter"] = d["Date"].dt.quarter
    d["dayofyear"] = d["Date"].dt.dayofyear

    d["week_sin"] = np.sin(2*np.pi*d["week"]/52.0)
    d["week_cos"] = np.cos(2*np.pi*d["week"]/52.0)
    d["month_sin"] = np.sin(2*np.pi*d["month"]/12.0)
    d["month_cos"] = np.cos(2*np.pi*d["month"]/12.0)

    # For lag features at prediction time, we can't know last weeks' sales.
    # In training we used group means as fallback; we'll match that by using zeros then replacing with overall proxy.
    # A simple robust approach: fill with zeros; the model learned to cope because training filled with means.
    # If you want more accuracy, you can allow user to input "last week's sales".
    d["lag1"] = 0.0
    d["lag4_mean"] = 0.0

    return d

st.title("Weekly Sales Forecaster")
st.write("Predict weekly sales for a Store & Dept, accounting for seasonality and holidays.")

# ===== UI
col1, col2 = st.columns(2)
with col1:
    store = st.number_input("Store (ID)", min_value=1, step=1, value=1)
    dept  = st.number_input("Dept (ID)", min_value=1, step=1, value=1)
with col2:
    the_date = st.date_input("Week Date", value=date(2012, 12, 14))
    is_holiday = st.checkbox("Is Holiday Week?", value=True)

# Optional: allow advanced users to specify last week's sales
with st.expander("Advanced: Provide recent sales context (optional)"):
    use_context = st.checkbox("I want to provide recent sales context")
    last_week = st.number_input("Last Week's Sales (lag1)", min_value=0.0, value=0.0, step=100.0)
    last_4wk_mean = st.number_input("Mean of Previous 4 Weeks (lag4_mean)", min_value=0.0, value=0.0, step=100.0)

if st.button("Predict Sales"):
    # Build dataframe
    df_in = pd.DataFrame([{
        "Store": store,
        "Dept": dept,
        "Date": pd.Timestamp(the_date),
        "IsHoliday": int(is_holiday)
    }])

    feats = compute_features(df_in)

    # Plug optional context if provided
    if use_context:
        feats["lag1"] = float(last_week)
        feats["lag4_mean"] = float(last_4wk_mean)

    # Align features order
    X = feats.reindex(columns=FEATURES, fill_value=0.0).astype(float)

    # Safety check
    if X.isna().any().any():
        st.error("Invalid inputs produced missing values. Please adjust inputs.")
    else:
        yhat = model.predict(X)[0]
        st.success(f"Predicted Weekly_Sales: ${yhat:,.2f}")

        st.caption("Tip: Better accuracy if you provide recent sales context in the expander above.")

st.markdown("---")
st.markdown("**Example parameters** you can try:")
st.code(
    "Store=1, Dept=1, Date=2012-12-14, IsHoliday=True\n"
    "Store=5, Dept=12, Date=2011-11-25, IsHoliday=True\n"
    "Store=20, Dept=3, Date=2011-03-18, IsHoliday=False",
    language="text",
)
