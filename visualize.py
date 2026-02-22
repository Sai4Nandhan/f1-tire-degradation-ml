import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

model = joblib.load("model/tire_model.pkl")

laps = np.arange(1, 71)

input_data = pd.DataFrame({
    "lap_number": laps,
    "tire_compound": np.zeros(70),
    "track_temperature": np.full(70, 40),
    "fuel_load": np.linspace(110, 5, 70),
    "driving_style": np.full(70, 0.8),
    "weather_condition": np.zeros(70),
    "tire_temperature": np.full(70, 100),
    "pit_stop": np.zeros(70)
})

predictions = model.predict(input_data)

plt.figure()
plt.plot(laps, predictions)
plt.xlabel("Lap Number")
plt.ylabel("Predicted Tire Degradation (%)")
plt.title("Lap-wise Tire Degradation (Soft Tire)")
plt.grid(True)
plt.show()
