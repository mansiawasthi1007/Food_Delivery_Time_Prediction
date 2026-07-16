# 🍔 Food Delivery Time Prediction System

## 📌 Project Overview

The Food Delivery Time Prediction System is a Machine Learning project that predicts the estimated delivery time of a food order based on various delivery-related factors such as distance, weather, traffic level, time of day, vehicle type, preparation time, and courier experience.

The project uses the Linear Regression algorithm and provides a simple Streamlit web application where users can enter delivery details and get the predicted delivery time.

---

## ✨ Features

- Predicts food delivery time
- User-friendly Streamlit interface
- Data preprocessing and cleaning
- Label Encoding for categorical data
- Machine Learning using Linear Regression
- Data visualization using Matplotlib

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit

---

## 📂 Dataset Features

The dataset contains the following features:

- Distance (km)
- Weather
- Traffic Level
- Time of Day
- Vehicle Type
- Preparation Time (minutes)
- Courier Experience (years)

**Target Variable**

- Delivery Time (minutes)

---

## 📊 Visualizations

The project includes the following graphs:

- Delivery Time Distribution
- Average Delivery Time by Weather
- Average Delivery Time by Traffic Level
- Correlation Heatmap

---

## 📷 Project Screenshots

### Average Delivery Time by Traffic

![Average Delivery Time by Traffic](images/average_delivery_time_by_traffic.png)

### Average Delivery Time by Weather

![Average Delivery Time by Weather](images/average_delivery_time_by_weather.png)

### Correlation Heatmap

![Correlation Heatmap](images/correlation_heatmap.png)

### Delivery Time Distribution

![Delivery Time Distribution](images/delivery_time_distribution.png)

### Streamlit Application

![Streamlit Application](images/streamlit_app.png)

### Average Delivery Time by Weather

![Average Delivery Time by Weather](images/average_delivery_time_by_weather.png)

### Average Delivery Time by Traffic Level

![Average Delivery Time by Traffic Level](images/average_delivery_time_by_traffic.png)

### Correlation Heatmap

![Correlation Heatmap](images/correlation_heatmap.png)

---

## 🚀 How to Run

1. Clone the repository.
2. Install the required libraries.
3. Run the Machine Learning model.
4. Launch the Streamlit application.

Commands:

```bash
pip install -r requirements.txt

python food_delivery_prediction.py

streamlit run app.py
```

---

## 📁 Project Structure

```text
Food_Delivery_Time_Prediction/
│
├── .vscode/
├── dataset/
│   └── Food_Delivery_Times.csv
│
├── images/
│   ├── average_delivery_time_by_traffic.png
│   ├── average_delivery_time_by_weather.png
│   ├── correlation_heatmap.png
│   ├── delivery_time_distribution.png
│   └── streamlit_app.png
│
├── models/
├── app.py
├── delivery_time_model.pkl
├── food_delivery_prediction.py
├── README.md
└── requirements.txt
```

---

## 📌 Conclusion

This project demonstrates the complete Machine Learning workflow, including data preprocessing, feature encoding, model training, prediction, data visualization, and deployment using Streamlit.

---

## 👩‍💻 Author

**Mansi Awasthi**