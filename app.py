import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------
# Load Saved Assets
# -------------------------
model = joblib.load("best_rf_model.pkl")


# -------------------------
# Preprocessing Function
# -------------------------
def preprocess_input(df, columns_order=None):

    df = df.copy()

    df["stops"] = df["stops"].map({"zero":0,"one":1,"two_or_more":2})
    df["class"] = df["class"].map({"Economy":0,"Business":1})

    df['duration_hours'] = df['duration'].astype(int)
    df['duration_minutes'] = ((df['duration']-df['duration_hours'])*60).round().astype(int)

    df['flight'] = df['flight'].str.extract(r'([A-Za-z]+)')
    freq_map = joblib.load("flight_freq.pkl")
    df["flight_freq"] = df["flight"].map(freq_map).fillna(0)

    cat_cols = [
        "destination_city",
        "source_city",
        "departure_time",
        "arrival_time",
        "airline",
    ]

    existing_cols = [c for c in cat_cols if c in df.columns]
    df = pd.get_dummies(df, columns=existing_cols, drop_first=True)

    df.drop(columns=["flight","duration"], inplace=True)

    # align if provided
    if columns_order is not None:
        for col in columns_order:
            if col not in df:
                df[col] = 0
        df = df[columns_order]

    return df


# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Flight Price Predictor", layout="centered")

st.title("✈ Flight Price Prediction")

airline = st.selectbox("Airline", ["Indigo","Air India","Vistara","SpiceJet","GO_FIRST"])

flight = st.text_input("Flight Code", "AI203")

source = st.selectbox("Source City",
                      ["Delhi","Mumbai","Bangalore","Kolkata","Hyderabad","Chennai"])

destination = st.selectbox("Destination City",
                           ["Delhi","Mumbai","Bangalore","Kolkata","Hyderabad","Chennai"])

departure_time = st.selectbox("Departure Time",
                              ["Early Morning","Morning","Afternoon","Evening","Night","Late Night"])

arrival_time = st.selectbox("Arrival Time",
                            ["Early Morning","Morning","Afternoon","Evening","Night","Late Night"])

stops = st.selectbox("Stops", ["zero","one","two_or_more"])

travel_class = st.selectbox("Class", ["Economy","Business"])

duration = st.number_input("Duration (hours)", 0.5, 20.0, 2.5)

days_left = st.slider("Days Left", 1, 60, 10)


# -------------------------
# Predict
# -------------------------
if st.button("Predict Price"):

    input_df = pd.DataFrame({
        "airline":[airline],
        "flight":[flight],
        "source_city":[source],
        "departure_time":[departure_time],
        "stops":[stops],
        "arrival_time":[arrival_time],
        "destination_city":[destination],
        "class":[travel_class],
        "duration":[duration],
        "days_left":[days_left]
    })

    columns_order = model.feature_names_in_

    processed = preprocess_input(input_df,columns_order)

    pred_log = model.predict(processed)[0]
    prediction = np.exp(pred_log)

    # st.success(f"💰 Predicted Price: ₹ {prediction:.2f}")
    st.markdown(f"""
### 💰 Predicted Price  
# ₹ {prediction:,.2f}
""")

## streamlit run app.py
