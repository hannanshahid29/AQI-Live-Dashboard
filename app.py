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

# 4. Fetch Live API Data (Cached for 15 mins to avoid rate limits)
@st.cache_data(ttl=900)
def fetch_aqi_data(city="Lahore", limit=100):
    url = "https://api.openaq.org/v2/measurements"
    # Note: API key is safely hidden in Streamlit Secrets!
    headers = {"X-API-Key": st.secrets["OPENAQ_API_KEY"]}
    params = {"city": city, "limit": limit, "order_by": "datetime", "sort": "desc"}
    
    try:
        response = requests.get(url, headers=headers, params=params)
        if response.status_code == 200:
            data = response.json().get("results", [])
            if len(data) == 0:
                st.error("Success connecting to OpenAQ, but their Lahore sensors are currently reporting no data.")
            return pd.DataFrame(data)
        else:
            # THIS TELLS US THE EXACT PROBLEM
            st.error(f"API Error Code {response.status_code}: {response.text}")
            return pd.DataFrame()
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
