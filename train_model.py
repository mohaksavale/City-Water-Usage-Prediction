import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("city_water_usage.csv")

# Encode city
le = LabelEncoder()
data['City'] = le.fit_transform(data['City'])

# Features and target
X = data.drop("Water_Usage_Liters", axis=1)
y = data["Water_Usage_Liters"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("water_model.pkl", "wb"))
pickle.dump(le, open("label_encoder.pkl", "wb"))

print("Model trained successfully")