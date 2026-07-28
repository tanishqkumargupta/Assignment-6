import requests
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

headers = {"User-Agent": "Mozilla/5.0"}

def fetch_weather(city, latitude, longitude):
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={latitude}"
        f"&longitude={longitude}"
        f"&hourly=temperature_2m,relative_humidity_2m,surface_pressure,wind_speed_10m"
        f"&forecast_days=7"
    )

    response = requests.get(url, headers=headers, timeout=30)

    if response.status_code != 200:
        raise Exception(f"API Error for {city}: {response.text}")

    data = response.json()

    df = pd.DataFrame({
        "Temperature": data["hourly"]["temperature_2m"],
        "Humidity": data["hourly"]["relative_humidity_2m"],
        "Pressure": data["hourly"]["surface_pressure"],
        "WindSpeed": data["hourly"]["wind_speed_10m"]
    })

    df["City"] = city

    return df


# -----------------------------
# Fetch data from two cities
# -----------------------------

delhi = fetch_weather("Delhi", 28.6139, 77.2090)
shimla = fetch_weather("Shimla", 31.1048, 77.1734)

# Combine datasets
df = pd.concat([delhi, shimla], ignore_index=True)

# -----------------------------
# Create Target Variable
# -----------------------------

df["Weather_Class"] = df["Temperature"].apply(
    lambda x: "Warm" if x >= 25 else "Cool"
)

print("\nFirst Five Records\n")
print(df.head())

print("\nMissing Values\n")
print(df.isnull().sum())

print("\nWeather Class Distribution\n")
print(df["Weather_Class"].value_counts())

# -----------------------------
# Features and Target
# -----------------------------

X = df[["Temperature", "Humidity", "Pressure", "WindSpeed"]]
y = df["Weather_Class"]

encoder = LabelEncoder()
y = encoder.fit_transform(y)

# -----------------------------
# Train-Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -----------------------------
# Standardization
# -----------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# SVM Model
# -----------------------------

model = SVC(kernel="rbf", random_state=42)

model.fit(X_train, y_train)

# -----------------------------
# Prediction
# -----------------------------

y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------

print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))