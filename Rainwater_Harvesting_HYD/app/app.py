# ============================================
# Flask Web App – Hyderabad Rainwater Harvesting with
# Tank Placement Optimization & Water Demand Estimation
# ============================================

from flask import Flask, render_template, request
import cv2
import numpy as np
import os
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pandas as pd
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================
# Function: Detect Rooftop Area
# ============================
def detect_rooftop_area(image_path, scale_factor=0.25):
    img = cv2.imread(image_path)
    if img is None:
        return None, 0
    
    img = cv2.resize(img, (800, 800))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_px = sum(cv2.contourArea(c) for c in contours)

    # Assume each pixel = scale_factor m² (adjust using real map scale)
    area_m2 = area_px * scale_factor

    cv2.drawContours(img, contours, -1, (0, 255, 0), 2)
    out_path = os.path.join(UPLOAD_FOLDER, "detected.jpg")
    cv2.imwrite(out_path, img)

    return out_path, area_m2

# ============================
# Function: Rainfall Forecast (SARIMA)
# ============================
def forecast_rainfall():
    data_path = r"C:\yashu\Rainwater_Harvesting_HYD\data\hyd-monthly-rains.csv"
    df = pd.read_csv(data_path)

    # Drop any extra columns like 'Annual' or 'TOTAL'
    df = df.iloc[:, :13]
    df.columns = ['Year', 'Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']

    df_long = df.melt(id_vars=['Year'], var_name='Month', value_name='Rainfall_mm')
    month_map = {'Jan':1,'Feb':2,'Mar':3,'Apr':4,'May':5,'Jun':6,'Jul':7,'Aug':8,'Sep':9,'Oct':10,'Nov':11,'Dec':12}
    df_long['Month_num'] = df_long['Month'].map(month_map)
    df_long['Date'] = pd.to_datetime(df_long['Year'].astype(int).astype(str) + '-' + df_long['Month_num'].astype(str) + '-01')
    df = df_long[['Date','Rainfall_mm']].set_index('Date').sort_index()
    df['Rainfall_mm'] = df['Rainfall_mm'].interpolate()

    model = SARIMAX(df['Rainfall_mm'], order=(1,1,1), seasonal_order=(1,1,1,12))
    results = model.fit(disp=False)
    forecast = results.get_forecast(steps=12)
    return forecast.predicted_mean.mean()  # average rainfall over next year (mm)

# ============================
# Function: Water Volume Calculation
# ============================
def calculate_water(area_m2, avg_rain_mm):
    runoff_coefficient = 0.85
    rainfall_m = avg_rain_mm / 1000
    harvested_m3 = area_m2 * rainfall_m * runoff_coefficient
    harvested_litres = harvested_m3 * 1000
    savings_rs = harvested_litres * 0.002
    return harvested_litres, savings_rs

# ============================
# Function: Tank Optimization + Water Demand Estimation
# ============================
def tank_optimization(uploaded_image_name=None, area_m2=0):
    """
    Dynamically runs optimization using the latest uploaded image.
    The uploaded image name becomes the building name.
    """
    # If no uploaded image, fallback demo
    if uploaded_image_name is None:
        uploaded_image_name = "Uploaded_Building"
    
    # Example: if you want to simulate multiple nearby buildings, you can add small random variations
    df = pd.DataFrame({
        "Building": [uploaded_image_name],
        "Area_m2": [area_m2],
        "Latitude": [17.5445],
        "Longitude": [78.5732]
    })

    # Step 1: Use rainfall forecast
    avg_rain_mm = forecast_rainfall()
    runoff_coefficient = 0.85
    rainfall_m = avg_rain_mm / 1000
    df["Harvested_m3"] = df["Area_m2"] * rainfall_m * runoff_coefficient
    df["Harvested_Litres"] = df["Harvested_m3"] * 1000

    # Step 2: Estimate demand
    df["Estimated_Persons"] = (df["Area_m2"] / 10).astype(int)
    df["Monthly_Demand_L"] = df["Estimated_Persons"] * 135 * 30
    df["Sufficiency_Percent"] = (df["Harvested_Litres"] / df["Monthly_Demand_L"]) * 100

    # Step 3: Tank placement (just one building = one cluster)
    df["Tank_Cluster"] = 0
    df["Tank_Latitude"] = df["Latitude"]
    df["Tank_Longitude"] = df["Longitude"]

    centroids = df[["Tank_Latitude", "Tank_Longitude"]].drop_duplicates().reset_index(drop=True)
    centroids["Tank_ID"] = ["Tank_1"]

    return df, centroids


# ============================
# Flask Routes
# ============================
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        if file:
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)

            detected_path, area_m2 = detect_rooftop_area(path)
            avg_rain = forecast_rainfall()
            litres, savings = calculate_water(area_m2, avg_rain)

            # Run optimization model
            df, centroids = tank_optimization(uploaded_image_name=file.filename, area_m2=area_m2)
            table_data = df.to_dict(orient="records")
            tank_data = centroids.to_dict(orient="records")

            return render_template(
                "index.html",
                detected_img=detected_path,
                area=round(area_m2, 2),
                rainfall=round(avg_rain, 2),
                litres=round(litres, 2),
                savings=round(savings, 2),
                table_data=table_data,
                tank_data=tank_data
            )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
