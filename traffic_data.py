import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_traffic_data(
    locations=['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
    start_date='2025-05-01',
    days=7,
    start_hour=6,
    end_hour=23,
    seed=42,
    roadblock_prob=0.05,
    accident_prob=0.03
):
    np.random.seed(seed)
    data = []

    for location in locations:
        for day_offset in range(days):
            date = datetime.strptime(start_date, '%Y-%m-%d') + timedelta(days=day_offset)
            for hour in range(start_hour, end_hour + 1):
                timestamp = date + timedelta(hours=hour)
                base_traffic = np.random.randint(50, 150)
                if 8 <= hour <= 10 or 17 <= hour <= 19:
                    traffic_volume = base_traffic + np.random.randint(50, 100)
                else:
                    traffic_volume = base_traffic + np.random.randint(-20, 30)
                traffic_volume = max(10, traffic_volume)
                roadblock = 1 if np.random.rand() < roadblock_prob else 0
                accident = 1 if np.random.rand() < accident_prob else 0
                data.append([location, timestamp.strftime('%Y-%m-%d %H:%M:%S'), traffic_volume, roadblock, accident])

    df = pd.DataFrame(data, columns=['location_id', 'timestamp', 'traffic_volume', 'roadblock', 'accident'])
    return df

df = generate_synthetic_traffic_data()
df.to_csv('traffic_data_large.csv', index=False)
print("Synthetic traffic dataset created.")
