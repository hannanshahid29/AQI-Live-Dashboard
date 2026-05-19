import streamlit as st
import pandas as pd
import requests
import joblib
import plotly.express as px
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh

# 1. Page Configuration
st.set_page_config(page_title="Real-Time AQI Analytics", layout="wide")
st.title("🌍 Real-Time AQI Analytics Pipeline")

# 2. Auto-Refresh Rule (Every 15 minutes)
# 15 mins * 60 secs * 1000 ms = 900000
st_autorefresh(interval=900000, key="data_refresh")

# 3. Load the Machine Learning Model
@st.cache_resource
def load_model():
    return joblib.load("aqi_model.pkl")

rf_model = load_model()

# 4. Fetch Live API Data (OpenAQ v3 Migration)
@st.cache_data(ttl=900)
def fetch_aqi_data(city="Lahore", limit=100):
    headers = {"X-API-Key": st.secrets["OPENAQ_API_KEY"]}
    
    # V3 requires GPS coordinates instead of city names. (Lahore: 31.5204 N, 74.3587 E)
    lat, lon = 31.5204, 74.3587
    loc_url = f"https://api.openaq.org/v3/locations?coordinates={lat},{lon}&radius=25000&limit=1"
    
    try:
        # Step 1: Find the main active sensor station in Lahore
        loc_res = requests.get(loc_url, headers=headers)
        if loc_res.status_code != 200:
            st.error(f"API v3 Location Error: {loc_res.text}")
            return pd.DataFrame()
            
        locations = loc_res.json().get("results", [])
        if not locations:
            st.error("OpenAQ has no active sensors in Lahore right now.")
            return pd.DataFrame()
            
        # Step 2: Map the V3 sensor IDs to pollutant names (e.g., Sensor 3916 -> 'pm25')
        sensor_map = {}
        for sensor in locations[0].get("sensors", []):
            sensor_map[sensor["id"]] = sensor["parameter"]["name"]
            
        # Step 3: Fetch the last 24 hours of trend data for each sensor
        formatted_data = []
        for s_id, param in sensor_map.items():
            # We only track the 6 pollutants your Machine Learning model was trained on
            if param not in ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co']:
                continue
                
            m_url = f"https://api.openaq.org/v3/sensors/{s_id}/measurements?limit=24"
            m_res = requests.get(m_url, headers=headers)
            if m_res.status_code == 200:
                for reading in m_res.json().get("results", []):
                    # Safely extract V3 date formats and values
                    dt_obj = reading.get("period", {}).get("datetimeTo", reading.get("datetime", {}))
                    val = reading.get("value", 0)
                    
                    # Format exactly how the Streamlit UI expects it
                    formatted_data.append({
                        "parameter": param,
                        "value": val,
                        "date": {"local": dt_obj.get("local", "")}
                    })
                    
        return pd.DataFrame(formatted_data)
        
    except Exception as e:
        st.error(f"Connection failed: {e}")
        return pd.DataFrame()

# 5. Determine AQI Category 
def get_aqi_category(aqi):
    if aqi <= 50: return "Good", "green"
    elif aqi <= 100: return "Satisfactory", "lightgreen"
    elif aqi <= 200: return "Moderate", "yellow"
    elif aqi <= 300: return "Poor", "orange"
    elif aqi <= 400: return "Very Poor", "red"
    else: return "Severe", "darkred"

# MAIN DASHBOARD LOGIC 
st.write("Fetching live air quality data...")
api_df = fetch_aqi_data()

if not api_df.empty:
    # 6. Process the Data (Long to Wide format to match Kaggle training)
    api_df['datetime'] = api_df['date'].apply(lambda x: x['local'])
    live_df = api_df.pivot_table(index='datetime', columns='parameter', values='value').reset_index()
    live_df = live_df.sort_values('datetime', ascending=False)
    
    # Ensure all required features exist
    features = ['pm25', 'pm10', 'no2', 'so2', 'o3', 'co']
    for col in features:
        if col not in live_df.columns:
            live_df[col] = 0.0
            
    live_df = live_df.fillna(0) # Handle missing values in the pivot
    
    # 7. Make Live Prediction
    current_reading = live_df.iloc[0:1] # Get the most recent hour
    predicted_aqi = rf_model.predict(current_reading[features])[0]
    category, color = get_aqi_category(predicted_aqi)
    
    # --- UI LAYOUT ---
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Current Live Prediction")
        # Gauge Chart for AQI
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = predicted_aqi,
            title = {'text': f"Predicted Category: {category}"},
            gauge = {'axis': {'range': [None, 500]},
                     'bar': {'color': color},
                     'steps': [
                         {'range': [0, 50], 'color': "lightgray"},
                         {'range': [51, 100], 'color': "gray"}],
                     }
        ))
        st.plotly_chart(fig_gauge, use_container_width=True)
        
    with col2:
        st.subheader("Current Pollutant Breakdown")
        # Bar Chart for Pollutants
        current_pollutants = current_reading[features].iloc[0].sort_values()
        fig_bar = px.bar(x=current_pollutants.values, y=current_pollutants.index, 
                         orientation='h', labels={'x': 'Concentration', 'y': 'Pollutant'},
                         color_discrete_sequence=['#3498db'])
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()
    
    # 8. Historical Trend Chart
    st.subheader("Recent Pollution Trends (Last 100 Readings)")
    # We will plot PM2.5 and PM10 as the primary indicators of trend
    fig_line = px.line(live_df, x='datetime', y=['pm25', 'pm10'], 
                       labels={'value': 'Concentration', 'datetime': 'Time'},
                       title="PM2.5 and PM10 Trends")
    st.plotly_chart(fig_line, use_container_width=True)
    
else:
    st.warning("Awaiting data from API...")
