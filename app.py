import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import r2_score, mean_squared_error

# ------------------- TITLE -------------------
st.title("🚴‍♀ Bike Sharing Demand Prediction App")

# ------------------- LOAD MODEL -------------------
# Make sure your model file (random_forest_regressor_day.pkl) is uploaded to the Colab working directory
model_file = "random_forest_regressor_day.pkl"

try:
    model = joblib.load(model_file)
    st.success("✅ Model loaded successfully!")
except:
    st.error("❌ Model file not found. Please upload 'random_forest_regressor_day.pkl' to the Colab folder.")

# ------------------- SIDEBAR INPUTS -------------------
st.sidebar.header("Enter Features")

season = st.sidebar.selectbox("Season", [1, 2, 3, 4])
weathersit = st.sidebar.selectbox("Weather Situation", [1, 2, 3, 4])
temp = st.sidebar.slider("Temperature (normalized)", 0.0, 1.0, 0.5)
atemp = st.sidebar.slider("Feels-like Temperature (normalized)", 0.0, 1.0, 0.5)
hum = st.sidebar.slider("Humidity (normalized)", 0.0, 1.0, 0.5)
windspeed = st.sidebar.slider("Windspeed (normalized)", 0.0, 1.0, 0.3)

input_data = pd.DataFrame({
    'season': [season],
    'weathersit': [weathersit],
    'temp': [temp],
    'atemp': [atemp],
    'hum': [hum],
    'windspeed': [windspeed]
})

# ------------------- SHOW INPUTS -------------------
st.write("### 🧾 Input Data Preview")
st.dataframe(input_data)

# ------------------- PREDICT -------------------
if st.button("🔮 Predict Bike Count"):
    try:
        prediction = model.predict(input_data)
        st.success(f"🚲 Predicted Bike Count: *{int(prediction[0])}*")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ------------------- UPLOAD CSV & EVALUATE MODEL ACCURACY -------------------
st.write("### 📂 Upload CSV to Evaluate Model Accuracy")
uploaded_file = st.file_uploader("Upload your test dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    uploaded_file = st.file_uploader("Upload your test dataset (CSV)")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # ✅ Keep only the required columns
    df = df[['season', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'cnt']]

    st.write("Input Data Preview", df.head())
   
    # 🔹 Model was trained using only these columns:
expected_features = ['season', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed']

uploaded_file = st.file_uploader("Upload your test dataset (CSV)")
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # ✅ Keep only the required columns
    st.write("Input Data Preview", df.head())

    # Expected features that model was trained on
    expected_features = ['season', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed']

    # ✅ Check if expected columns are present
    missing = [col for col in expected_features if col not in df.columns]
    if missing:
        st.error(f"Uploaded CSV is missing columns: {missing}")
    else:
        # ✅ Use only expected features
        X = df[expected_features]

        # If target column is present (for accuracy check)
        if 'cnt' in df.columns:
            y_true = df['cnt']
            y_pred = model.predict(X)
            
            from sklearn.metrics import r2_score, mean_squared_error
            r2 = r2_score(y_true, y_pred)
            rmse = mean_squared_error(y_true, y_pred, squared=False)

            st.success(f"✅ Model Accuracy Results:\nR² Score: {r2:.3f}\nRMSE: {rmse:.3f}")
        else:
            st.info("Target column ('cnt') not found — showing predictions only.")
            preds = model.predict(X)
            st.write(preds)

        # If cnt column is present, evaluate; otherwise, just predict
        if 'cnt' in df.columns:
            y_true = df['cnt']
            y_pred = model.predict(X)

            r2 = r2_score(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))

            st.metric("R² Score", f"{r2:.3f}")
            st.metric("RMSE", f"{rmse:.2f}")

            # 🔹 Line chart: Actual vs Predicted
            chart_data = pd.DataFrame({
                "Actual Count": y_true,
                "Predicted Count": y_pred
            })
            st.write("### 📊 Actual vs Predicted Bike Counts")
            st.line_chart(chart_data)
        else:
            # Predict only
            y_pred = model.predict(X)
            st.write("Predicted Bike Counts:", y_pred[:10])