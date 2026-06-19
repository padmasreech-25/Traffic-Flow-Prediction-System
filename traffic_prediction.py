import os
import warnings

# Suppress TensorFlow logs except errors
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  

# Suppress warnings from sklearn and others
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import keras
from keras.models import Sequential
from keras.layers import Dense, LSTM
import matplotlib.pyplot as plt
import networkx as nx

# Load data
df = pd.read_csv('traffic_data_large.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour
df['day'] = df['timestamp'].dt.dayofweek  # Monday=0
# Encode locations
le = LabelEncoder()
df['location_enc'] = le.fit_transform(df['location_id'])

# Sort data for time series
df = df.sort_values(['location_enc', 'timestamp'])

# -------------------------
# Helper function to classify traffic level
# -------------------------
def get_traffic_level(volume):
    if volume < 50:
        return "Low"
    elif 50 <= volume < 100:
        return "Medium"
    else:
        return "High"

# -------------------------
# Prepare LSTM for Traffic Volume Prediction
# -------------------------
sequence_length = 3

def create_lstm_dataset(data, seq_length=sequence_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        seq_x = data[i:i+seq_length]
        seq_y = data[i+seq_length]
        X.append(seq_x)
        y.append(seq_y)
    return np.array(X), np.array(y)

X_list, y_list = [], []

location_groups = df.groupby('location_enc')
for loc, group in location_groups:
    group_sorted = group.sort_values('timestamp')
    volumes = group_sorted['traffic_volume'].values
    scaler = MinMaxScaler()
    volumes_scaled = scaler.fit_transform(volumes.reshape(-1,1)).flatten()

    X_loc, y_loc = create_lstm_dataset(volumes_scaled)
    if len(X_loc) > 0:
        X_list.append(X_loc)
        y_list.append(y_loc)

X = np.vstack(X_list)
y = np.hstack(y_list)

X = X.reshape((X.shape[0], X.shape[1], 1))

model_lstm = Sequential([
    LSTM(50, activation='relu', input_shape=(sequence_length,1)),
    Dense(1)
])
model_lstm.compile(optimizer='adam', loss='mse')
model_lstm.fit(X, y, epochs=20, batch_size=32, verbose=0)

# -------------------------
# Random Forest for Incidents
# -------------------------
features = ['location_enc', 'hour', 'day', 'traffic_volume']

X_rf = df[features]
y_roadblock = df['roadblock']
y_accident = df['accident']

X_train_rb, X_test_rb, y_train_rb, y_test_rb = train_test_split(X_rf, y_roadblock, test_size=0.2, random_state=42)
X_train_ac, X_test_ac, y_train_ac, y_test_ac = train_test_split(X_rf, y_accident, test_size=0.2, random_state=42)

rf_roadblock = RandomForestClassifier(n_estimators=100, random_state=42)
rf_accident = RandomForestClassifier(n_estimators=100, random_state=42)

rf_roadblock.fit(X_train_rb, y_train_rb)
rf_accident.fit(X_train_ac, y_train_ac)

# -------------------------
# Route Graph
# -------------------------
G = nx.Graph()
locations = le.classes_.tolist()
edges = [
    ('A', 'B'), ('B', 'C'), ('C', 'D'), ('D', 'E'),
    ('A', 'F'), ('F', 'G'), ('G', 'E'),
    ('B', 'H'), ('H', 'I'), ('I', 'J'), ('J', 'E')
]
for u, v in edges:
    G.add_edge(u, v, weight=10)

# -------------------------
# Prediction Functions
# -------------------------
def predict_traffic(location, last_traffic_volume_seq):
    seq = np.array(last_traffic_volume_seq).reshape((1, sequence_length, 1))
    pred_scaled = model_lstm.predict(seq, verbose=0)
    return pred_scaled[0,0]

def predict_incidents(location_enc, hour, day, traffic_volume):
    sample = pd.DataFrame([[location_enc, hour, day, traffic_volume]], columns=features)
    rb_prob = rf_roadblock.predict_proba(sample)[0][1]
    ac_prob = rf_accident.predict_proba(sample)[0][1]
    return rb_prob, ac_prob

def suggest_route(start, end):
    def get_weight(u, v):
        try:
            loc_u_enc = le.transform([u])[0]
            loc_v_enc = le.transform([v])[0]

            def get_last_traffic(loc_enc):
                data_loc = df[df['location_enc'] == loc_enc].sort_values('timestamp')
                traffic_vols = data_loc['traffic_volume'].values
                if len(traffic_vols) < sequence_length:
                    avg = data_loc['traffic_volume'].mean()
                    return [avg]*sequence_length
                else:
                    return traffic_vols[-sequence_length:]

            last_u = get_last_traffic(loc_u_enc)
            last_v = get_last_traffic(loc_v_enc)

            scaler = MinMaxScaler()
            last_u_scaled = scaler.fit_transform(np.array(last_u).reshape(-1,1)).flatten()
            last_v_scaled = scaler.fit_transform(np.array(last_v).reshape(-1,1)).flatten()

            pred_traffic_u = predict_traffic(u, last_u_scaled)
            pred_traffic_v = predict_traffic(v, last_v_scaled)

            pred_traffic_u = pred_traffic_u * max(last_u)
            pred_traffic_v = pred_traffic_v * max(last_v)

            hour_now = datetime.now().hour
            day_now = datetime.now().weekday()

            rb_u, ac_u = predict_incidents(loc_u_enc, hour_now, day_now, pred_traffic_u)
            rb_v, ac_v = predict_incidents(loc_v_enc, hour_now, day_now, pred_traffic_v)

            base_weight = G[u][v]['weight']

            weight = base_weight + (pred_traffic_u + pred_traffic_v)/20 + (rb_u + rb_v + ac_u + ac_v)*15
            return weight
        except Exception:
            return G[u][v]['weight']

    G_pred = G.copy()
    for u, v in G_pred.edges():
        G_pred[u][v]['weight'] = get_weight(u, v)

    try:
        path = nx.dijkstra_path(G_pred, source=start, target=end, weight='weight')
        path_weight = nx.dijkstra_path_length(G_pred, source=start, target=end, weight='weight')
    except nx.NetworkXNoPath:
        return [], float('inf')

    return path, path_weight

# -------------------------
# Runtime Input and Output
# -------------------------
def main():
    print("Available locations:", locations)
    start = input("Enter start location: ").strip()
    end = input("Enter end location: ").strip()

    if start not in locations or end not in locations:
        print("Invalid locations entered!")
        return

    loc_start_enc = le.transform([start])[0]
    loc_end_enc = le.transform([end])[0]

    def get_last_traffic(location_enc):
        data_loc = df[df['location_enc'] == location_enc].sort_values('timestamp')
        traffic_vols = data_loc['traffic_volume'].values
        if len(traffic_vols) < sequence_length:
            avg = data_loc['traffic_volume'].mean()
            return [avg]*sequence_length
        else:
            return traffic_vols[-sequence_length:]

    last_traffic_start = get_last_traffic(loc_start_enc)
    last_traffic_end = get_last_traffic(loc_end_enc)

    scaler_start = MinMaxScaler()
    last_traffic_start_scaled = scaler_start.fit_transform(np.array(last_traffic_start).reshape(-1,1)).flatten()
    scaler_end = MinMaxScaler()
    last_traffic_end_scaled = scaler_end.fit_transform(np.array(last_traffic_end).reshape(-1,1)).flatten()

    current_traffic_start = last_traffic_start[-1]
    next_traffic_start = predict_traffic(start, last_traffic_start_scaled) * max(last_traffic_start)

    current_traffic_end = last_traffic_end[-1]
    next_traffic_end = predict_traffic(end, last_traffic_end_scaled) * max(last_traffic_end)

    hour_now = datetime.now().hour
    day_now = datetime.now().weekday()

    rb_start, ac_start = predict_incidents(loc_start_enc, hour_now, day_now, current_traffic_start)
    rb_end, ac_end = predict_incidents(loc_end_enc, hour_now, day_now, current_traffic_end)

    print(f"\nTraffic Prediction for {start}:")
    print(f" Current hour traffic volume: {current_traffic_start:.0f} ({get_traffic_level(current_traffic_start)})")
    print(f" Next hour predicted traffic volume: {next_traffic_start:.0f} ({get_traffic_level(next_traffic_start)})")
    print(f" Roadblock risk probability: {rb_start:.2f}")
    print(f" Accident risk probability: {ac_start:.2f}")

    print(f"\nTraffic Prediction for {end}:")
    print(f" Current hour traffic volume: {current_traffic_end:.0f} ({get_traffic_level(current_traffic_end)})")
    print(f" Next hour predicted traffic volume: {next_traffic_end:.0f} ({get_traffic_level(next_traffic_end)})")
    print(f" Roadblock risk probability: {rb_end:.2f}")
    print(f" Accident risk probability: {ac_end:.2f}")

    route, cost = suggest_route(start, end)
    if route:
        print(f"\nSuggested best route from {start} to {end}: {' -> '.join(route)}")
        print(f"Estimated route cost (lower is better): {cost:.2f}")

        pos = nx.spring_layout(G)
        plt.figure(figsize=(10,6))
        nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=700, font_weight='bold')
        path_edges = list(zip(route, route[1:]))
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, edge_color='r', width=3)
        plt.title('Suggested Route Highlighted in Red')
        plt.show()
    else:
        print("No route found between the locations.")

if __name__ == '__main__':
    main()
