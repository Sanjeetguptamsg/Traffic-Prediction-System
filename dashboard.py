import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

# Load model info
with open('model_info.json', 'r') as f:
    model_info = json.load(f)
seq_length = model_info['sequence_length']
feature_columns = model_info['feature_columns']
mae = model_info.get('test_mae', None)
rmse = model_info.get('test_rmse', None)
r2 = model_info.get('test_r2', None)

# Load scaler using joblib
scaler = joblib.load('traffic_scaler.pkl')

# Load data and model
@st.cache_data
def load_data():
    df = pd.read_csv('cleaned_traffic_data.csv', parse_dates=['minute'])
    return df

def load_model():
    return tf.keras.models.load_model('lstm_traffic_model.h5', compile=False)

def create_sequences_scaled(data, seq_length, feature_columns, scaler):
    xs = []
    for i in range(len(data) - seq_length):
        x = data.iloc[i:i+seq_length][feature_columns].values
        x_scaled = scaler.transform(x)
        xs.append(x_scaled)
    return np.array(xs)

df = load_data()
model = load_model()

# --- Dashboard Header ---
st.title('🚦 Traffic Prediction Dashboard')
st.markdown('''
**Welcome!** This dashboard predicts and visualizes vehicle traffic at major junctions using a deep learning model trained on real ANPR data.

**How to use:**
- Select a **Junction** and **Arm** (direction) from the sidebar.
- View predicted vs actual vehicle counts, hourly patterns, and congestion heatmaps.
- See summary statistics and model performance below.
''')

# --- Sidebar ---
st.sidebar.header('🔧 Controls')
st.sidebar.markdown('Select a traffic junction and direction arm to view predictions and stats.')
junctions = df['JUNCTION_NAME'].unique()
junction = st.sidebar.selectbox('Select Junction', junctions, help='Choose the traffic junction to analyze.')
arms = df[df['JUNCTION_NAME'] == junction]['ARM_CODE'].unique()
arm = st.sidebar.selectbox('Select Arm', arms, help='Choose the direction arm at the selected junction.')

# --- Model Performance ---
st.sidebar.header('📊 Model Performance')
if mae is not None and rmse is not None and r2 is not None:
    st.sidebar.success(f"Test MAE: {mae:.2f}\nTest RMSE: {rmse:.2f}\nTest R²: {r2:.2f}")
else:
    st.sidebar.info('Model metrics not available.')

# --- Data Selection ---
df_sel = df[(df['JUNCTION_NAME'] == junction) & (df['ARM_CODE'] == arm)].sort_values('minute')

# --- Summary Statistics ---
st.header('📈 Traffic Summary')
if not df_sel.empty:
    st.markdown(f"**Junction:** `{junction}`  |  **Arm:** `{arm}`  |  **Records:** {len(df_sel)}")
    col1, col2, col3 = st.columns(3)
    col1.metric('Avg. Vehicle Count/min', f"{df_sel['vehicle_count'].mean():.2f}")
    col2.metric('Max Vehicle Count/min', f"{df_sel['vehicle_count'].max():.0f}")
    col3.metric('Min Vehicle Count/min', f"{df_sel['vehicle_count'].min():.0f}")
else:
    st.warning('No data available for this selection.')

# --- Prediction ---
if len(df_sel) > seq_length:
    X_pred = create_sequences_scaled(df_sel, seq_length, feature_columns, scaler)
    preds = model.predict(X_pred).flatten()
    actual = df_sel['vehicle_count'].values[seq_length:]
    time_idx = df_sel['minute'].values[seq_length:]
else:
    preds = np.array([])
    actual = np.array([])
    time_idx = np.array([])

# --- Time Series Plot ---
st.header('🕒 Actual vs Predicted Vehicle Count')
st.markdown('This plot shows the number of vehicles detected per minute (actual vs model prediction).')
fig1, ax1 = plt.subplots(figsize=(10,4))
if len(preds) > 0:
    ax1.plot(time_idx, actual, label='Actual', marker='o', color='tab:blue', alpha=0.7)
    ax1.plot(time_idx, preds, label='Predicted', marker='x', color='tab:orange', alpha=0.7)
    ax1.set_xlabel('Time (Minute)')
    ax1.set_ylabel('Vehicle Count')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.3)
    st.pyplot(fig1)
else:
    st.info('Not enough data for prediction. Try a different junction/arm.')

# --- Bar Chart: Hourly Pattern ---
st.header('⏰ Average Vehicle Count by Hour')
st.markdown('This bar chart shows the average number of vehicles detected for each hour of the day.')
df_hour = df_sel.groupby('hour')['vehicle_count'].mean().reset_index()
fig2, ax2 = plt.subplots()
ax2.bar(df_hour['hour'], df_hour['vehicle_count'], color='tab:green', alpha=0.7)
ax2.set_xlabel('Hour of Day (0-23)')
ax2.set_ylabel('Avg Vehicle Count')
ax2.set_xticks(range(0,24))
ax2.grid(True, linestyle='--', alpha=0.3)
st.pyplot(fig2)

# --- Heatmap: Congestion ---
st.header('🌡️ Congestion Heatmap')
st.markdown('This heatmap shows average vehicle counts by day of week and hour. Brighter colors indicate higher congestion.')
df_heat = df_sel.groupby(['day_of_week', 'hour'])['vehicle_count'].mean().unstack(fill_value=0)
fig3, ax3 = plt.subplots(figsize=(8,4))
sns.heatmap(df_heat, cmap='YlOrRd', ax=ax3, annot=True, fmt='.0f', cbar_kws={'label': 'Avg Vehicle Count'})
ax3.set_xlabel('Hour of Day (0=Midnight)')
ax3.set_ylabel('Day of Week (0=Mon, 6=Sun)')
st.pyplot(fig3)

st.markdown('---')
st.markdown('''
**Legend:**
- **Junction:** Traffic intersection name
- **Arm:** Direction/road at the junction
- **Vehicle Count:** Number of unique vehicles detected per minute
- **Predicted:** Model forecast for next-minute vehicle count
- **Congestion:** Higher values = more vehicles/minute
''') 