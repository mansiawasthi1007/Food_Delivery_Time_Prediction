# ============================
# Import Required Libraries
# ============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================
# Load the Dataset
# ============================

df = pd.read_csv("dataset/Food_Delivery_Times.csv")


# ============================
# Display the First 5 Rows
# ============================

print("First 5 Rows of the Dataset:\n")
print(df.head())


# ============================
# Check Dataset Shape
# ============================

print("\nShape of the Dataset:")
print(df.shape)


# ============================
# Dataset Information
# ============================

print("\nDataset Information:\n")
df.info()


# ============================
# Check Missing Values
# ============================

print("\nMissing Values in Each Column:\n")
print(df.isnull().sum())


# ============================
# Statistical Summary
# ============================

print("\nStatistical Summary:\n")
print(df.describe())


# ============================
# Data Cleaning
# ============================

# Fill missing values in categorical columns

weather_mode = df["Weather"].mode()[0]
df["Weather"] = df["Weather"].fillna(weather_mode)

traffic_mode = df["Traffic_Level"].mode()[0]
df["Traffic_Level"] = df["Traffic_Level"].fillna(traffic_mode)

time_mode = df["Time_of_Day"].mode()[0]
df["Time_of_Day"] = df["Time_of_Day"].fillna(time_mode)

# Fill missing values in numerical column

experience_median = df["Courier_Experience_yrs"].median()
df["Courier_Experience_yrs"] = df["Courier_Experience_yrs"].fillna(experience_median)


# ============================
# Verify Missing Values
# ============================

print("\nMissing Values After Cleaning:\n")
print(df.isnull().sum())


# ============================
# Encode Categorical Data
# ============================

# Create LabelEncoder object

label_encoder = LabelEncoder()

# Convert text columns into numbers

df["Weather"] = label_encoder.fit_transform(df["Weather"])

df["Traffic_Level"] = label_encoder.fit_transform(df["Traffic_Level"])

df["Time_of_Day"] = label_encoder.fit_transform(df["Time_of_Day"])

df["Vehicle_Type"] = label_encoder.fit_transform(df["Vehicle_Type"])


# ============================
# Display Encoded Dataset
# ============================

print("\nFirst 5 Rows After Encoding:\n")
print(df.head())


# ============================
# Feature Selection
# ============================

# Input Features
X = df.drop(["Order_ID", "Delivery_Time_min"], axis=1)

# Target Variable
y = df["Delivery_Time_min"]

print("\nFeatures (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())


# ============================
# Split the Dataset
# ============================

# Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)


# ============================
# Train the Machine Learning Model
# ============================

# Create the Linear Regression model

model = LinearRegression()

# Train the model

model.fit(X_train, y_train)

print("\nModel Trained Successfully!")


# ============================
# Make Predictions
# ============================

# Predict delivery time

y_pred = model.predict(X_test)

print("\nPredicted Delivery Time:\n")
print(y_pred[:5])


# ============================
# Model Evaluation
# ============================

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = mse ** 0.5

r2 = r2_score(y_test, y_pred)

print("\nMean Absolute Error (MAE):", mae)

print("Mean Squared Error (MSE):", mse)

print("Root Mean Squared Error (RMSE):", rmse)

print("R2 Score:", r2)


# ============================
# Save the Trained Model
# ============================

joblib.dump(model, "delivery_time_model.pkl")

print("\nModel saved successfully!")


# ============================
# Data Visualization
# ============================


# ============================
# Delivery Time Distribution
# ============================

plt.figure(figsize=(8,5))

plt.hist(df["Delivery_Time_min"], bins=20)

plt.title("Distribution of Delivery Time")

plt.xlabel("Delivery Time (minutes)")

plt.ylabel("Number of Orders")

plt.grid(True)

plt.savefig("images/delivery_time_distribution.png")

plt.show()


# ============================
# Average Delivery Time by Weather
# ============================

plt.figure(figsize=(8,5))

df.groupby("Weather")["Delivery_Time_min"].mean().plot(kind="bar")

plt.title("Average Delivery Time by Weather")

plt.xlabel("Weather")

plt.ylabel("Average Delivery Time (minutes)")

plt.grid(True)

plt.savefig("images/average_delivery_time_by_weather.png")

plt.show()


# ============================
# Average Delivery Time by Traffic Level
# ============================

plt.figure(figsize=(8,5))

df.groupby("Traffic_Level")["Delivery_Time_min"].mean().plot(kind="bar")

plt.title("Average Delivery Time by Traffic Level")

plt.xlabel("Traffic Level")

plt.ylabel("Average Delivery Time (minutes)")

plt.grid(True)

plt.savefig("images/average_delivery_time_by_traffic.png")

plt.show()


# ============================
# Correlation Heatmap
# ============================

plt.figure(figsize=(8,6))

correlation = df.corr(numeric_only=True)

plt.imshow(correlation, cmap="coolwarm")

plt.colorbar()

plt.xticks(range(len(correlation.columns)), correlation.columns, rotation=45)

plt.yticks(range(len(correlation.columns)), correlation.columns)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("images/correlation_heatmap.png")

plt.show()