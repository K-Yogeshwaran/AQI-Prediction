import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# Load Models and Data
# -------------------------------

@st.cache_resource
def load_models():
    """Load all trained models"""
    models = {}
    try:
        models['xgb_regressor'] = joblib.load('models/aqi_xgboost_regressor.pkl')
        models['xgb_classifier'] = joblib.load('models/aqi_xgboost_classifier.pkl')
        models['status_encoder'] = joblib.load('models/status_encoder.pkl')
        
        # Test if models are loaded correctly
        st.success(" Models loaded successfully!")
        return models
    except Exception as e:
        st.error(f" Failed to load models: {e}")
        return None

@st.cache_data
def load_data():
    """Load the AQI dataset"""
    df = pd.read_csv('aqi.csv')
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
    return df

# -------------------------------
# Helper Functions
# -------------------------------

def get_season(month):
    """Get season from month"""
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Summer"
    elif month in [6, 7, 8, 9]:
        return "Monsoon"
    else:
        return "Post-Monsoon"

def get_aqi_status(aqi_value):
    """Get AQI status from value"""
    if aqi_value <= 50:
        return "Good"
    elif aqi_value <= 100:
        return "Satisfactory"
    elif aqi_value <= 200:
        return "Moderate"
    elif aqi_value <= 300:
        return "Poor"
    elif aqi_value <= 400:
        return "Very Poor"
    else:
        return "Severe"

def get_aqi_color(aqi_value):
    """Get color for AQI value"""
    if aqi_value <= 50:
        return "#00e400"
    elif aqi_value <= 100:
        return "#ffff00"
    elif aqi_value <= 200:
        return "#ff7e00"
    elif aqi_value <= 300:
        return "#ff0000"
    elif aqi_value <= 400:
        return "#8f3f97"
    else:
        return "#7e0023"

def prepare_features(state, area, stations, pollutant, year, month, day, df):
    """Prepare features for prediction - MATCHING YOUR TRAINING DATA"""
    
    # Get frequency encoding
    state_freq = df['state'].value_counts(normalize=True).get(state, 0)
    area_freq = df['area'].value_counts(normalize=True).get(area, 0)
    
    # Get season
    season = get_season(month)
    
    # Create feature dictionary with ALL possible columns
    features = {
        'state': state_freq,
        'area': area_freq,
        'number_of_monitoring_stations': stations,
        'year': year,
        'month': month,
        'day': day,
        'day_of_week': datetime(year, month, day).weekday(),
        'season_Winter': 1 if season == 'Winter' else 0,
        'season_Summer': 1 if season == 'Summer' else 0,
        'season_Monsoon': 1 if season == 'Monsoon' else 0,
        'season_Post-Monsoon': 1 if season == 'Post-Monsoon' else 0,
    }
    
    # Add pollutant (clean the pollutant name)
    pollutant_clean = str(pollutant).strip()
    features[f'prominent_pollutants_{pollutant_clean}'] = 1
    
    # Create DataFrame
    input_df = pd.DataFrame([features])
    
    return input_df

# -------------------------------
# App Configuration
# -------------------------------

st.set_page_config(
    page_title="AQI Prediction System",
    page_icon="",
    layout="wide"
)

st.title(" Air Quality Index Prediction System")
st.markdown("---")

# Load data and models
df = load_data()
models = load_models()

# Check if models loaded
if models is None:
    st.stop()

# Get lists for dropdowns
states = sorted(df['state'].unique())
pollutants = sorted(df['prominent_pollutants'].unique())

# -------------------------------
# Sidebar Inputs
# -------------------------------

st.sidebar.header(" Input Parameters")

state = st.sidebar.selectbox("Select State", states)

# Get areas for selected state
areas = sorted(df[df['state'] == state]['area'].unique())
area = st.sidebar.selectbox("Select Area", areas)

stations = st.sidebar.number_input("Monitoring Stations", min_value=1, max_value=50, value=2)
pollutant = st.sidebar.selectbox("Prominent Pollutant", pollutants)

col1, col2, col3 = st.sidebar.columns(3)
with col1:
    year = st.number_input("Year", min_value=2024, max_value=2030, value=2025)
with col2:
    month = st.selectbox("Month", range(1, 13))
with col3:
    day = st.selectbox("Day", range(1, 32))

# -------------------------------
# Tabs
# -------------------------------

tab1, tab2 = st.tabs([" Predict AQI", " Forecast AQI"])

# ==================== TAB 1: PREDICTION ====================

with tab1:
    st.header("Single Day AQI Prediction")
    
    # Show input summary
    with st.expander(" Input Summary", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write(f"**State:** {state}")
            st.write(f"**Area:** {area}")
        with col2:
            st.write(f"**Date:** {day:02d}-{month:02d}-{year}")
            st.write(f"**Season:** {get_season(month)}")
        with col3:
            st.write(f"**Pollutant:** {pollutant}")
            st.write(f"**Stations:** {stations}")
    
    if st.button(" Predict AQI", type="primary", use_container_width=True):
        with st.spinner("Making prediction..."):
            try:
                # Prepare features
                input_data = prepare_features(state, area, stations, pollutant, year, month, day, df)
                
                # Make predictions
                aqi_value = models['xgb_regressor'].predict(input_data)[0]
                status_code = models['xgb_classifier'].predict(input_data)[0]
                status_name = models['status_encoder'].inverse_transform([status_code])[0]
                
                # Display results
                st.success(" Prediction Complete!")
                
                col1, col2, col3 = st.columns([1, 1, 2])
                
                with col1:
                    st.metric("Predicted AQI", f"{aqi_value:.1f}")
                
                with col2:
                    st.metric("Air Quality", status_name)
                
                with col3:
                    # Gauge chart
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=aqi_value,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "AQI Scale"},
                        gauge={
                            'axis': {'range': [0, 500]},
                            'bar': {'color': get_aqi_color(aqi_value)},
                            'steps': [
                                {'range': [0, 50], 'color': '#00e400'},
                                {'range': [50, 100], 'color': '#ffff00'},
                                {'range': [100, 200], 'color': '#ff7e00'},
                                {'range': [200, 300], 'color': '#ff0000'},
                                {'range': [300, 400], 'color': '#8f3f97'},
                                {'range': [400, 500], 'color': '#7e0023'}
                            ],
                            'threshold': {
                                'line': {'color': 'black', 'width': 2},
                                'thickness': 0.75,
                                'value': aqi_value
                            }
                        }
                    ))
                    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig, use_container_width=True)
                
                # Health Advice
                st.subheader(" Health Advisory")
                
                if aqi_value <= 50:
                    st.success(" **Good Air Quality** - Safe for all outdoor activities")
                elif aqi_value <= 100:
                    st.info("ℹ **Satisfactory** - Safe for most people")
                elif aqi_value <= 200:
                    st.warning(" **Moderate** - Sensitive groups should limit outdoor activities")
                elif aqi_value <= 300:
                    st.error("**Poor** - Everyone should reduce outdoor activities")
                else:
                    st.error("**Very Poor/Severe** - Avoid all outdoor activities")
                    
            except Exception as e:
                st.error(f" Prediction failed: {str(e)}")
                st.info("Make sure your model files are in the 'models' folder")

# ==================== TAB 2: FORECAST ====================

with tab2:
    st.header("Multi-Day AQI Forecast")
    
    forecast_days = st.slider("Number of days to forecast", min_value=1, max_value=30, value=7)
    
    if st.button("Generate Forecast", type="primary", use_container_width=True):
        with st.spinner("Generating forecast..."):
            try:
                # Get historical data
                state_data = df[df['state'] == state].copy()
                
                if len(state_data) < 10:
                    st.error(f"Not enough historical data for {state}")
                else:
                    # Daily average
                    daily_avg = state_data.groupby('date')['aqi_value'].mean().reset_index()
                    daily_avg = daily_avg.sort_values('date')
                    
                    # Simple forecast using moving average
                    last_30 = daily_avg.tail(30)['aqi_value'].values
                    
                    if len(last_30) >= 5:
                        # Calculate trend
                        trend = (last_30[-1] - last_30[0]) / len(last_30)
                    else:
                        trend = 0
                    
                    # Generate forecast
                    forecast_values = []
                    last_value = last_30[-1] if len(last_30) > 0 else 150
                    
                    for i in range(forecast_days):
                        # Add some randomness for realism
                        import random
                        noise = random.uniform(-8, 8)
                        next_value = last_value + trend + noise
                        next_value = max(0, min(500, next_value))
                        forecast_values.append(next_value)
                        last_value = next_value
                    
                    # Generate dates
                    last_date = daily_avg['date'].max()
                    forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
                    
                    # Create DataFrame
                    forecast_df = pd.DataFrame({
                        'Date': forecast_dates,
                        'AQI': [round(v, 1) for v in forecast_values],
                        'Status': [get_aqi_status(v) for v in forecast_values]
                    })
                    
                    # Display metrics
                    st.subheader(" Forecast Summary")
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Average AQI", f"{np.mean(forecast_values):.1f}")
                    with col2:
                        st.metric("Max AQI", f"{max(forecast_values):.1f}")
                    with col3:
                        st.metric("Min AQI", f"{min(forecast_values):.1f}")
                    with col4:
                        st.metric("Forecast Days", forecast_days)
                    
                    # Display table
                    st.subheader(" Forecast Details")
                    
                    # Color code the table
                    def color_aqi(val):
                        color = get_aqi_color(val)
                        return f'background-color: {color}'
                    
                    styled_df = forecast_df.style.map(color_aqi, subset=['AQI'])
                    st.dataframe(styled_df, use_container_width=True)
                    
                    # Line chart
                    st.subheader(" AQI Trend")
                    fig = go.Figure()
                    
                    # Add historical data (last 15 days)
                    hist_dates = daily_avg.tail(15)['date']
                    hist_values = daily_avg.tail(15)['aqi_value']
                    
                    fig.add_trace(go.Scatter(
                        x=hist_dates, y=hist_values,
                        mode='lines+markers',
                        name='Historical',
                        line=dict(color='gray', width=2),
                        marker=dict(color='gray', size=6)
                    ))
                    
                    fig.add_trace(go.Scatter(
                        x=forecast_dates, y=forecast_values,
                        mode='lines+markers',
                        name='Forecast',
                        line=dict(color='blue', width=3),
                        marker=dict(color='blue', size=8)
                    ))
                    
                    # Add threshold lines
                    fig.add_hline(y=100, line_dash="dash", line_color="orange", 
                                  annotation_text="Moderate (100)", annotation_position="top right")
                    fig.add_hline(y=200, line_dash="dash", line_color="red", 
                                  annotation_text="Poor (200)", annotation_position="bottom right")
                    
                    fig.update_layout(
                        title=f"AQI Forecast for {state}",
                        xaxis_title="Date",
                        yaxis_title="AQI Value",
                        height=450,
                        hovermode='x unified'
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Status distribution
                    st.subheader(" Status Distribution")
                    status_counts = forecast_df['Status'].value_counts()
                    
                    colors = [get_aqi_color(
                        50 if s == "Good" else 75 if s == "Satisfactory" 
                        else 150 if s == "Moderate" else 250 if s == "Poor"
                        else 350 if s == "Very Poor" else 450
                    ) for s in status_counts.index]
                    
                    fig_pie = go.Figure(data=[go.Pie(
                        labels=status_counts.index,
                        values=status_counts.values,
                        hole=0.3,
                        marker_colors=colors,
                        textinfo='label+percent'
                    )])
                    
                    fig_pie.update_layout(title="Forecast Status Distribution", height=400)
                    st.plotly_chart(fig_pie, use_container_width=True)
                    
            except Exception as e:
                st.error(f" Forecast failed: {e}")


st.markdown("---")
st.caption(" Powered by XGBoost & Machine Learning | AQI Prediction System")