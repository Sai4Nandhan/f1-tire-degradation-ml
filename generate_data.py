import numpy as np
import pandas as pd
import os

np.random.seed(42)
NUM_SAMPLES = 4000

# -----------------------------
# Track definitions (NAME BASED)
# -----------------------------
TRACKS = {
    "Bahrain": (57, 1.1),
    "Jeddah": (50, 0.9),
    "Melbourne": (58, 1.0),
    "Suzuka": (53, 1.2),
    "Shanghai": (56, 1.1),
    "Miami": (57, 1.0),
    "Imola": (63, 1.2),
    "Monaco": (78, 0.7),
    "Barcelona": (66, 1.1),
    "Montreal": (70, 1.0),
    "Spielberg": (71, 1.3),
    "Silverstone": (52, 1.2),
    "Budapest": (70, 1.3),
    "Spa": (44, 1.1),
    "Zandvoort": (72, 1.4),
    "Monza": (53, 0.8),
    "Singapore": (61, 1.5),
    "Austin": (56, 1.2),
    "Mexico": (71, 1.0),
    "Sao Paulo": (71, 1.1),
    "Las Vegas": (50, 0.9),
    "Abu Dhabi": (58, 1.2)
}

track_names = np.random.choice(list(TRACKS.keys()), NUM_SAMPLES)
max_laps = np.array([TRACKS[t][0] for t in track_names])
track_abrasiveness = np.array([TRACKS[t][1] for t in track_names])

lap_number = np.array([
    np.random.randint(1, max_laps[i] + 1)
    for i in range(NUM_SAMPLES)
])

# Core features
tire_compound = np.random.choice([0, 1, 2], NUM_SAMPLES)
track_temperature = np.random.uniform(20, 50, NUM_SAMPLES)
fuel_load = np.random.uniform(5, 110, NUM_SAMPLES)
driving_style = np.random.uniform(0.3, 1.0, NUM_SAMPLES)

weather_condition = np.random.choice([0, 1], NUM_SAMPLES, p=[0.75, 0.25])
tire_temperature = np.random.uniform(70, 120, NUM_SAMPLES)
pit_stop = np.random.choice([0, 1], NUM_SAMPLES, p=[0.9, 0.1])

# Linear degradation formula
lap_degradation = (
    0.22 * lap_number +
    0.04 * track_temperature +
    0.03 * fuel_load +
    14 * driving_style -
    5 * tire_compound +
    6 * weather_condition +
    0.05 * tire_temperature +
    8 * track_abrasiveness -
    20 * pit_stop
)

lap_degradation += np.random.normal(0, 4, NUM_SAMPLES)
lap_degradation = np.clip(lap_degradation, 0, 100)

df = pd.DataFrame({
    "lap_number": lap_number,
    "tire_compound": tire_compound,
    "track_temperature": track_temperature,
    "fuel_load": fuel_load,
    "driving_style": driving_style,
    "weather_condition": weather_condition,
    "tire_temperature": tire_temperature,
    "pit_stop": pit_stop,
    "track_abrasiveness": track_abrasiveness,
    "lap_degradation": lap_degradation
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/f1_tire_data.csv", index=False)

print("Dataset generated with track names mapped internally.")


