import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

df = pd.read_csv("data/f1_tire_data.csv")

X = df.drop("lap_degradation", axis=1)
y = df["lap_degradation"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Linear Regression Performance")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 3))

print("\nModel Coefficients:")
print(pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}))

os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/tire_model.pkl")

print("Model saved successfully.")


