import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import re
from datetime import timedelta, datetime

# Set random seed for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# File path
EXCEL_FILE = 'ANPR_NoidaData 1.xlsx'
CLEANED_CSV = 'cleaned_traffic_data.csv'
MODEL_FILE = 'lstm_model.h5'

# 1. Read all sheets and combine
sheets = pd.ExcelFile(EXCEL_FILE).sheet_names
df_list = []
required_cols = ['JUNCTION_NAME', 'ANPRT_TEXT', 'NP_COLOR', 'TXN_DATE', 'ARM_CODE', 'PROJECT_CODE', 'SPEED', 'VEH_CLASS', 'VEH_MAKE', 'VEH_COLOR', 'VEH_MODEL', 'VEH_SPEED_LIMIT']
for sheet in sheets:
    df = pd.read_excel(EXCEL_FILE, sheet_name=sheet, engine='openpyxl')
    # Ensure all required columns exist
    for col in required_cols:
        if col not in df.columns:
            df[col] = np.nan
    df_list.append(df)
df = pd.concat(df_list, ignore_index=True)

# Standardize 'NA' strings to np.nan only in object columns
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].replace('NA', np.nan)

# 2. Drop unused columns
drop_cols = ['NP_COLOR', 'VEH_MAKE', 'VEH_COLOR', 'VEH_MODEL', 'VEH_SPEED_LIMIT']
df = df.drop(columns=[col for col in drop_cols if col in df.columns])

# 3. Clean and parse TXN_DATE as duration
def parse_duration(x):
    if pd.isnull(x):
        return np.nan
    # If it's a Timestamp or datetime, extract time since midnight
    if isinstance(x, (pd.Timestamp, datetime)):
        t = x.time()
        return timedelta(hours=t.hour, minutes=t.minute, seconds=t.second)
    x = str(x).strip()
    # Remove any non-numeric except : and .
    x = re.sub(r'[^0-9:.]', '', x)
    mmss_match = re.match(r'^(\d{1,3}):(\d{2})(\.\d+)?$', x)
    if mmss_match:
        mm = int(mmss_match.group(1))
        ss = int(mmss_match.group(2))
        return timedelta(minutes=mm, seconds=ss)
    hhmmss_match = re.match(r'^(\d{1,2}):(\d{2}):(\d{2})$', x)
    if hhmmss_match:
        hh = int(hhmmss_match.group(1))
        mm = int(hhmmss_match.group(2))
        ss = int(hhmmss_match.group(3))
        return timedelta(hours=hh, minutes=mm, seconds=ss)
    return np.nan

df['TXN_DURATION'] = df['TXN_DATE'].apply(parse_duration)
base_date = datetime(2020, 1, 1)
df['TXN_DATETIME'] = df['TXN_DURATION'].apply(lambda x: base_date + x if pd.notnull(x) else pd.NaT)

# Debug print: show first 10 values after parsing
print('Sample TXN_DATE:', df['TXN_DATE'].head(10).tolist())
print('Sample TXN_DURATION:', df['TXN_DURATION'].head(10).tolist())
print('Sample TXN_DATETIME:', df['TXN_DATETIME'].head(10).tolist())

# 4. Group by minute, JUNCTION_NAME, ARM_CODE
def group_and_aggregate(df):
    df['minute'] = df['TXN_DATETIME'].dt.floor('min')
    grouped = df.groupby(['minute', 'JUNCTION_NAME', 'ARM_CODE'])
    agg = grouped.agg(
        vehicle_count=('ANPRT_TEXT', 'nunique'),
        vehicle_count_2w=('VEH_CLASS', lambda x: (x == '2W').sum()),
        vehicle_count_lmv=('VEH_CLASS', lambda x: (x == 'LMV').sum()),
        avg_speed=('SPEED', 'mean')
    ).reset_index()
    return agg

df_agg = group_and_aggregate(df)

# Debug print: show shape and head after aggregation
print('Aggregated data shape:', df_agg.shape)
print(df_agg.head())

# 5. Add time-based features
df_agg['hour'] = df_agg['minute'].dt.hour
df_agg['day_of_week'] = df_agg['minute'].dt.dayofweek
df_agg['is_weekend'] = df_agg['day_of_week'].isin([5,6]).astype(int)
df_agg['is_peak_hour'] = df_agg['hour'].isin([8,9,17,18,19]).astype(int)

# 6. Export cleaned data
df_agg.to_csv(CLEANED_CSV, index=False)

# 7. Prepare data for LSTM (per junction/arm)
def create_sequences(data, seq_length=10):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x = data.iloc[i:i+seq_length][['vehicle_count', 'vehicle_count_2w', 'vehicle_count_lmv', 'avg_speed', 'hour', 'day_of_week', 'is_weekend', 'is_peak_hour']].values
        y = data.iloc[i+seq_length]['vehicle_count']
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# For simplicity, use all data (can be filtered by junction/arm in dashboard)
seq_length = 10
X, y = create_sequences(df_agg, seq_length)

# Debug print: show shape after sequence creation
print('Sequence X shape:', X.shape)
print('Sequence y shape:', y.shape)

# 8. Train/val/test split
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# 9. Build LSTM model
model = keras.Sequential([
    layers.Input(shape=(seq_length, X.shape[2])),
    layers.LSTM(64, return_sequences=False),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')

# 10. Train
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=20, batch_size=32)

# 11. Evaluate
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)
print(f"Test MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.2f}")

# 12. Save model
model.save(MODEL_FILE) 