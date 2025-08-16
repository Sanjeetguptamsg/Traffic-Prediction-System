import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
from datetime import timedelta, date, datetime as dt
# Add MySQL connector import
import mysql.connector

# --- Requirements Note ---
# Requires: pip install mysql-connector-python

# Load model info
with open('shashi_chowk/shashi_chowk_model_info.json', 'r') as f:
    model_info = json.load(f)
seq_length = model_info['sequence_length']
feature_columns = model_info['feature_columns']
perf = model_info.get('performance', {})
mae = perf.get('test_mae', None)
rmse = perf.get('test_rmse', None)
r2 = perf.get('test_r2', None)

# Load scaler using joblib
scaler = joblib.load('shashi_chowk/shashi_chowk_scaler.pkl')

# Load data and model
@st.cache_data
def load_data():
    # Connect to MySQL database
    conn = mysql.connector.connect(
        host='localhost',
        user='root',  # Change if your MySQL username is different
        password='',  # Fill in your MySQL password if set
        database='efkon_traffic_prediction'
    )
    query = "SELECT * FROM shashi_chowk_test_data"
    df = pd.read_sql(query, conn)
    conn.close()
    # Ensure 'minute' is datetime
    df['minute'] = pd.to_datetime(df['minute'])
    return df

def load_model():
    return tf.keras.models.load_model('shashi_chowk/shashi_chowk_lstm_model.h5', compile=False)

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
st.title('🚦 Shashi Chowk Traffic Prediction Dashboard')
st.markdown('''
**Welcome!** This dashboard predicts and visualizes vehicle traffic at Shashi Chowk using a deep learning model trained on real ANPR data.

**How to use:**
- Select an **Arm** (direction) from the sidebar.
- View predicted vs actual vehicle counts, hourly patterns, and congestion heatmaps.
- See summary statistics and model performance below.
''')

# --- Sidebar ---
st.sidebar.header('🔧 Controls')
st.sidebar.markdown('Select a direction arm to view predictions and stats.')
arms = df['ARM_CODE'].unique()
arm = st.sidebar.selectbox('Select Arm', arms, help='Choose the direction arm at Shashi Chowk.')

# --- Threshold Input ---
st.sidebar.markdown('---')
st.sidebar.header('🚨 Alert Threshold')
def_threshold = 1000
threshold = st.sidebar.number_input('Set cumulative vehicle count threshold for alert', min_value=1, max_value=100000, value=def_threshold, step=1, help='If the cumulative predicted vehicle count exceeds this value, you will be notified.')

# --- Date & Time Range Selection in Sidebar (±1 year from today) ---
one_year = timedelta(days=365)
today = pd.Timestamp(date.today())
min_selectable = (today - one_year).date()
max_selectable = (today + one_year).date()

def_time = (dt.strptime('00:00:00', '%H:%M:%S').time(), dt.strptime('23:59:00', '%H:%M:%S').time())

start_date = st.sidebar.date_input('Start Date', min_value=min_selectable, max_value=max_selectable, value=today.date())
end_date = st.sidebar.date_input('End Date', min_value=min_selectable, max_value=max_selectable, value=today.date())
start_time = st.sidebar.time_input('Start Time', value=def_time[0])
end_time = st.sidebar.time_input('End Time', value=def_time[1])

start_dt = pd.Timestamp.combine(start_date, start_time)
end_dt = pd.Timestamp.combine(end_date, end_time)

# --- Data Selection ---
df_sel = df[(df['ARM_CODE'] == arm)].sort_values('minute')
df_range = df_sel[(df_sel['minute'] >= start_dt) & (df_sel['minute'] <= end_dt)]

# --- Model Performance ---
st.sidebar.header('📊 Model Performance')
if mae is not None and rmse is not None and r2 is not None:
    st.sidebar.success(f"Test MAE: {mae:.2f}\nTest RMSE: {rmse:.2f}\nTest R²: {r2:.2f}")
else:
    st.sidebar.info('Model metrics not available.')

# --- Summary Statistics ---
st.header('📈 Traffic Summary')
if not df_range.empty:
    st.markdown(f"**Junction:** `Shashi Chowk`  |  **Arm:** `{arm}`  |  **Records:** {len(df_range)}")
    col1, col2, col3 = st.columns(3)
    col1.metric('Avg. Vehicle Count/min', f"{df_range['vehicle_count'].mean():.2f}")
    col2.metric('Max Vehicle Count/min', f"{df_range['vehicle_count'].max():.0f}")
    col3.metric('Min Vehicle Count/min', f"{df_range['vehicle_count'].min():.0f}")
else:
    st.warning('No data available for this selection.')

# --- Prediction for Range (Comparison or Only Prediction) ---
range_minutes = pd.date_range(start=start_dt, end=end_dt, freq='min')
if not df_range.empty and len(df_range) > seq_length:
    # Real data exists for the range, show comparison
    X_pred_range = create_sequences_scaled(df_range, seq_length, feature_columns, scaler)
    preds_range = model.predict(X_pred_range).flatten()
    actual_range = df_range['vehicle_count'].values[seq_length:]
    time_idx_range = df_range['minute'].values[seq_length:]
    # Cumulative sums
    cumulative_pred = np.sum(preds_range)
    cumulative_actual = np.sum(actual_range)
    # Alert for threshold
    if cumulative_pred > threshold:
        st.sidebar.warning(f'⚠️ Cumulative predicted vehicle count ({cumulative_pred:.0f}) exceeds threshold ({threshold})!')
    if np.any(preds_range > 50):
        st.warning('⚠️ High traffic alert: Predicted vehicle count exceeds 50 in the selected range!')
    st.header('🔍 Actual & Predicted Values for Selected Range')
    st.markdown(f"**Cumulative Predicted:** `{cumulative_pred:.0f}` | **Cumulative Actual:** `{cumulative_actual:.0f}`")
    df_display = pd.DataFrame({
        'Time': time_idx_range,
        'Actual': actual_range,
        'Predicted': preds_range
    })
    st.dataframe(df_display, use_container_width=True)
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(time_idx_range, actual_range, label='Actual', marker='o', color='tab:blue', alpha=0.7)
    ax.plot(time_idx_range, preds_range, label='Predicted', marker='x', color='tab:orange', alpha=0.7)
    ax.set_xlabel('Time')
    ax.set_ylabel('Vehicle Count')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.3)
    st.pyplot(fig)
else:
    # No real data: generate prediction using last available sequence
    st.header('🔍 Predicted Values for Selected Range (No Real Data Available)')
    st.info('No real data available for this date/time range. Showing only predicted values.')
    if len(df_sel) >= seq_length:
        last_seq = df_sel.iloc[-seq_length:][feature_columns].values
        last_seq_scaled = scaler.transform(last_seq)
        preds = []
        seq = last_seq_scaled.copy()
        for t, next_time in enumerate(range_minutes):
            pred = model.predict(seq[np.newaxis, :, :]).flatten()[0]
            preds.append(pred)
            # Prepare next input: shift left, append new features
            last_row = df_sel.iloc[-1][feature_columns].copy()
            # Update time-based features
            if 'hour' in feature_columns:
                last_row['hour'] = next_time.hour
            if 'day_of_week' in feature_columns:
                last_row['day_of_week'] = next_time.dayofweek
            if 'is_weekend' in feature_columns:
                last_row['is_weekend'] = int(next_time.dayofweek in [5,6])
            if 'is_peak_hour' in feature_columns:
                last_row['is_peak_hour'] = int(next_time.hour in [8,9,17,18,19])
            if 'vehicle_count' in feature_columns:
                last_row['vehicle_count'] = pred
            next_row = last_row.values.astype(float)
            seq = np.vstack([seq[1:], scaler.transform([next_row])])
        preds_range = np.array(preds)
        time_idx_range = range_minutes
        cumulative_pred = np.sum(preds_range)
        if cumulative_pred > threshold:
            st.sidebar.warning(f'⚠️ Cumulative predicted vehicle count ({cumulative_pred:.0f}) exceeds threshold ({threshold})!')
        if np.any(preds_range > 50):
            st.warning('⚠️ High traffic alert: Predicted vehicle count exceeds 50 in the selected range!')
        st.markdown(f"**Cumulative Predicted:** `{cumulative_pred:.0f}`")
        df_display = pd.DataFrame({
            'Time': time_idx_range,
            'Predicted': preds_range
        })
        st.dataframe(df_display, use_container_width=True)
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(time_idx_range, preds_range, label='Predicted', marker='x', color='tab:orange', alpha=0.7)
        ax.set_xlabel('Time')
        ax.set_ylabel('Vehicle Count')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        st.pyplot(fig)
    else:
        st.info('Not enough data to generate predictions for this arm.')

# --- Full-Day Prediction Graph ---
st.header('📆 Full-Day Prediction Graph')

# Allow date selection ±1 year from today
one_year = timedelta(days=365)
today = pd.Timestamp(date.today())
min_selectable = (today - one_year).date()
max_selectable = (today + one_year).date()

selected_day = st.date_input('Select a date for full-day prediction', min_value=min_selectable, max_value=max_selectable, value=today.date())

# Prepare 24-hour time range for the selected day
full_day_times = pd.date_range(
    start=pd.Timestamp.combine(selected_day, pd.Timestamp('00:00:00').time()),
    end=pd.Timestamp.combine(selected_day, pd.Timestamp('23:59:00').time()),
    freq='min'
)

# Get real data for the selected day (if any)
df_day = df_sel[(df_sel['minute'] >= full_day_times[0]) & (df_sel['minute'] <= full_day_times[-1])]

# Prepare input for prediction
if not df_day.empty and len(df_day) > seq_length:
    # If real data exists for the day, predict as before
    X_pred_day = create_sequences_scaled(df_day, seq_length, feature_columns, scaler)
    preds_day = model.predict(X_pred_day).flatten()
    actual_day = df_day['vehicle_count'].values[seq_length:]
    time_idx_day = df_day['minute'].values[seq_length:]
    # Alert for threshold
    if np.any(preds_day > 50):
        st.warning('⚠️ High traffic alert: Predicted vehicle count exceeds 50 for this day!')
    fig_day, ax_day = plt.subplots(figsize=(10,4))
    ax_day.plot(time_idx_day, actual_day, label='Actual', marker='o', color='tab:blue', alpha=0.7)
    ax_day.plot(time_idx_day, preds_day, label='Predicted', marker='x', color='tab:orange', alpha=0.7)
    ax_day.set_xlabel('Time')
    ax_day.set_ylabel('Vehicle Count')
    ax_day.set_title(f'24-hour Prediction for {selected_day}')
    ax_day.legend()
    ax_day.grid(True, linestyle='--', alpha=0.3)
    st.pyplot(fig_day)
else:
    # No real data: generate prediction using last available sequence
    st.info('No real data available for this date. Showing only predicted values.')
    # Use last available sequence from df_sel as input
    if len(df_sel) >= seq_length:
        last_seq = df_sel.iloc[-seq_length:][feature_columns].values
        last_seq_scaled = scaler.transform(last_seq)
        preds = []
        seq = last_seq_scaled.copy()
        # For each minute in the day, roll forward prediction
        for t in range(24*60):
            pred = model.predict(seq[np.newaxis, :, :]).flatten()[0]
            preds.append(pred)
            # Prepare next input: shift left, append new features
            # For future, we can only update time-based features (hour, day_of_week, etc.)
            next_time = full_day_times[t]
            # Use last known non-time features, update time features
            last_row = df_sel.iloc[-1][feature_columns].copy()
            # Update time-based features
            if 'hour' in feature_columns:
                last_row['hour'] = next_time.hour
            if 'day_of_week' in feature_columns:
                last_row['day_of_week'] = next_time.dayofweek
            if 'is_weekend' in feature_columns:
                last_row['is_weekend'] = int(next_time.dayofweek in [5,6])
            if 'is_peak_hour' in feature_columns:
                last_row['is_peak_hour'] = int(next_time.hour in [8,9,17,18,19])
            # For vehicle counts, use predicted value for next step
            if 'vehicle_count' in feature_columns:
                last_row['vehicle_count'] = pred
            # For avg_speed and other features, keep last known or set to mean/0
            # (customize as needed)
            next_row = last_row.values.astype(float)
            seq = np.vstack([seq[1:], scaler.transform([next_row])])
        preds_day = np.array(preds)
        time_idx_day = full_day_times
        fig_day, ax_day = plt.subplots(figsize=(10,4))
        ax_day.plot(time_idx_day, preds_day, label='Predicted', marker='x', color='tab:orange', alpha=0.7)
        ax_day.set_xlabel('Time')
        ax_day.set_ylabel('Vehicle Count')
        ax_day.set_title(f'24-hour Prediction for {selected_day}')
        ax_day.legend()
        ax_day.grid(True, linestyle='--', alpha=0.3)
        st.pyplot(fig_day)
        if np.any(preds_day > 50):
            st.warning('⚠️ High traffic alert: Predicted vehicle count exceeds 50 for this day!')
    else:
        st.info('Not enough data to generate predictions for this arm.')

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
- **Junction:** Traffic intersection name (Shashi Chowk)
- **Arm:** Direction/road at the junction
- **Vehicle Count:** Number of unique vehicles detected per minute
- **Predicted:** Model forecast for next-minute vehicle count
- **Congestion:** Higher values = more vehicles/minute
''') 