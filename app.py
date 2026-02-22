from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)
model = joblib.load("model/tire_model.pkl")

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

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    max_laps = None

    if request.method == "POST":
        track = request.form["track"]
        max_laps, abrasiveness = TRACKS[track]

        lap = int(request.form["lap"])
        lap = min(lap, max_laps)  # safety clamp

        data = {
            "lap_number": [lap],
            "tire_compound": [int(request.form["compound"])],
            "track_temperature": [float(request.form["track_temp"])],
            "fuel_load": [float(request.form["fuel"])],
            "driving_style": [float(request.form["style"])],
            "weather_condition": [int(request.form["weather"])],
            "tire_temperature": [float(request.form["tire_temp"])],
            "pit_stop": [int(request.form["pit"])],
            "track_abrasiveness": [abrasiveness]
        }

        df = pd.DataFrame(data)
        prediction = round(model.predict(df)[0], 2)

    return render_template(
        "index.html",
        prediction=prediction,
        tracks=TRACKS.keys(),
        max_laps=max_laps
    )

if __name__ == "__main__":
    app.run(debug=True)

