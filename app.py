import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
from datetime import datetime, timedelta
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# Load Models and Data
# -------------------------------

@st.cache_resource
def load_models():
    """Load all trained models and encoders"""
    models = {}
    try:
        # Load models directly
        models['xgb_regressor'] = joblib.load('models/aqi_xgboost_regressor.pkl')
        models['xgb_classifier'] = joblib.load('models/aqi_xgboost_classifier.pkl')
        models['status_encoder'] = joblib.load('models/status_encoder.pkl')
        models['lstm_scaler'] = joblib.load('models/lstm_scaler.pkl')
        
        # Check if models are fitted
        if not hasattr(models['xgb_regressor'], '_Booster'):
            st.warning("Regressor model may not be properly fitted")
        if not hasattr(models['xgb_classifier'], '_Booster'):
            st.warning("Classifier model may not be properly fitted")
        
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None
    return models

@st.cache_data
def load_data():
    """Load and preprocess the AQI dataset"""
    df = pd.read_csv('aqi.csv')
    
    # Basic preprocessing
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day'] = df['date'].dt.day
    df['day_of_week'] = df['date'].dt.dayofweek
    
    def get_season(month):
        if month in [12,1,2]:
            return "Winter"
        elif month in [3,4,5]:
            return "Summer"
        elif month in [6,7,8,9]:
            return "Monsoon"
        else:
            return "Post-Monsoon"
    
    df['season'] = df['month'].apply(get_season)
    
    # Store original values for reference
    return df

@st.cache_data
def get_preprocessing_mappings(_df):
    """Create frequency encoding mappings and feature lists"""
    df = _df.copy()
    
    # Frequency encoding for state and area
    freq_state = df['state'].value_counts(normalize=True)
    freq_area = df['area'].value_counts(normalize=True)
    
    # Get unique values for dropdowns
    unique_states = sorted(df['state'].unique())
    unique_areas = sorted(df['area'].unique())
    unique_pollutants = sorted(df['prominent_pollutants'].unique())
    
    # Create feature columns list (matching training)
    df_processed = pd.get_dummies(df, columns=['prominent_pollutants','season'], drop_first=True)
    feature_columns = df_processed.drop(columns=['aqi_value', 'air_quality_status', 'date', 'unit', 'note']).columns.tolist()
    
    return {
        'freq_state': freq_state,
        'freq_area': freq_area,
        'states': unique_states,
        'areas': unique_areas,
        'pollutants': unique_pollutants,
        'feature_columns': feature_columns
    }

# -------------------------------
# Helper Functions
# -------------------------------

def get_season(month):
    """Get season from month"""
    if month in [12,1,2]:
        return "Winter"
    elif month in [3,4,5]:
        return "Summer"
    elif month in [6,7,8,9]:
        return "Monsoon"
    else:
        return "Post-Monsoon"

def get_aqi_status(aqi_value):
    """Get AQI status from AQI value"""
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
    """Get color based on AQI value"""
    if aqi_value <= 50:
        return "#00e400"  # Green
    elif aqi_value <= 100:
        return "#ffff00"  # Yellow
    elif aqi_value <= 200:
        return "#ff7e00"  # Orange
    elif aqi_value <= 300:
        return "#ff0000"  # Red
    elif aqi_value <= 400:
        return "#8f3f97"  # Purple
    else:
        return "#7e0023"  # Maroon

def prepare_input_data(state, area, stations, pollutant, year, month, day, mappings):
    """Prepare input data for XGBoost models"""
    
    # Create input row with all features
    input_dict = {}
    
    # Frequency encoding for state and area
    input_dict['state'] = mappings['freq_state'].get(state, 0)
    input_dict['area'] = mappings['freq_area'].get(area, 0)
    input_dict['number_of_monitoring_stations'] = stations
    input_dict['year'] = year
    input_dict['month'] = month
    input_dict['day'] = day
    input_dict['day_of_week'] = datetime(year, month, day).weekday()
    
    # One-hot encoding for pollutants and seasons
    season = get_season(month)
    
    # Initialize all pollutant and season columns to 0
    for col in mappings['feature_columns']:
        if col.startswith('prominent_pollutants_') or col.startswith('season_'):
            input_dict[col] = 0
    
    # Set the specific pollutant and season
    pollutant_col = f'prominent_pollutants_{pollutant}'
    season_col = f'season_{season}'
    
    if pollutant_col in input_dict:
        input_dict[pollutant_col] = 1
    if season_col in input_dict:
        input_dict[season_col] = 1
    
    # Create DataFrame with correct column order
    input_df = pd.DataFrame([input_dict])
    
    # Ensure all columns are present and in correct order
    for col in mappings['feature_columns']:
        if col not in input_df.columns:
            input_df[col] = 0
    
    input_df = input_df[mappings['feature_columns']]
    
    return input_df

def prepare_lstm_data(state, forecast_days=30):
    """Prepare data for LSTM forecasting"""
    # Filter data for the selected state
    state_data = load_data()
    state_data = state_data[state_data['state'] == state]
    
    if len(state_data) < 60:  # Need minimum data for LSTM
        return None, None
    
    # Create daily averages
    daily_aqi = state_data.groupby('date')['aqi_value'].mean().reset_index()
    daily_aqi = daily_aqi.sort_values('date')
    
    # Get the last 30 days for sequence
    last_30_days = daily_aqi.tail(30)
    
    # Scale the data
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(last_30_days[['aqi_value']])
    
    return scaled_data, scaler

def forecast_with_lstm(state, forecast_days=7):
    """Generate AQI forecast using LSTM model"""
    try:
        # Load LSTM model
        from tensorflow.keras.models import load_model
        lstm_model = load_model('models/lstm_aqi_forecast.h5')
        
        # Prepare data
        scaled_data, scaler = prepare_lstm_data(state)
        
        if scaled_data is None:
            return None, "Insufficient historical data for this state"
        
        # Generate forecast
        forecast = []
        current_sequence = scaled_data[-30:].reshape(1, 30, 1)
        
        for _ in range(forecast_days):
            next_pred = lstm_model.predict(current_sequence, verbose=0)
            forecast.append(next_pred[0, 0])
            
            # Update sequence
            current_sequence = np.roll(current_sequence, -1, axis=1)
            current_sequence[0, -1, 0] = next_pred[0, 0]
        
        # Inverse transform
        forecast = np.array(forecast).reshape(-1, 1)
        forecast = scaler.inverse_transform(forecast)
        
        # Generate dates
        last_date = load_data()[load_data()['state'] == state]['date'].max()
        forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
        
        # Create forecast DataFrame
        forecast_df = pd.DataFrame({
            'date': forecast_dates,
            'aqi_value': forecast.flatten(),
            'status': [get_aqi_status(val) for val in forecast.flatten()]
        })
        
        return forecast_df, None
        
    except Exception as e:
        return None, f"LSTM forecasting error: {str(e)}"

# -------------------------------
# Streamlit App Configuration
# -------------------------------

st.set_page_config(
    page_title="AQI Prediction & Forecasting Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load models and data
models = load_models()
df = load_data()
mappings = get_preprocessing_mappings(df)

# -------------------------------
# Main Dashboard
# -------------------------------

st.title("🌍 Air Quality Index Prediction & Forecasting Dashboard")
st.markdown("### Advanced ML-powered AQI Analysis System")
st.write("---")

# -------------------------------
# Sidebar Inputs
# -------------------------------

st.sidebar.header("📊 Input Parameters")

# Location inputs
st.sidebar.subheader("📍 Location")
state = st.sidebar.selectbox("Select State", mappings['states'])
areas_for_state = sorted(df[df['state'] == state]['area'].unique())
area = st.sidebar.selectbox("Select Area", areas_for_state)

# Environmental inputs
st.sidebar.subheader("🌡️ Environmental Factors")
stations = st.sidebar.number_input(
    "Number of Monitoring Stations",
    min_value=1,
    max_value=50,
    value=2
)
pollutant = st.sidebar.selectbox("Prominent Pollutant", mappings['pollutants'])

# Date inputs
st.sidebar.subheader("📅 Date Selection")
year = st.sidebar.number_input("Year", min_value=2024, max_value=2030, value=2025)
month = st.sidebar.selectbox("Month", list(range(1, 13)))
day = st.sidebar.selectbox("Day", list(range(1, 32)))

# Forecast settings
st.sidebar.subheader("🔮 Forecast Settings")
forecast_days = st.sidebar.slider("Forecast Days", min_value=1, max_value=30, value=7)

# -------------------------------
# Main Content Area
# -------------------------------

# Create tabs for different functionalities
tab1, tab2, tab3 = st.tabs(["🎯 Single Prediction", "📈 Multi-Day Forecast", "📊 Model Comparison"])

with tab1:
    st.header("🎯 Single Day AQI Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Input Summary")
        st.write(f"**State:** {state}")
        st.write(f"**Area:** {area}")
        st.write(f"**Date:** {day:02d}-{month:02d}-{year}")
        st.write(f"**Pollutant:** {pollutant}")
        st.write(f"**Stations:** {stations}")
    
    with col2:
        st.subheader("Seasonal Info")
        season = get_season(month)
        st.write(f"**Season:** {season}")
        st.write(f"**Day of Week:** {datetime(year, month, day).strftime('%A')}")
    
    if st.button("🔮 Predict AQI", type="primary", use_container_width=True):
        with st.spinner("Processing prediction..."):
            try:
                # Prepare input data
                input_data = prepare_input_data(state, area, stations, pollutant, year, month, day, mappings)
                
                # Make predictions with error handling
                try:
                    aqi_prediction = models['xgb_regressor'].predict(input_data)[0]
                    status_from_aqi = get_aqi_status(aqi_prediction)
                except Exception as reg_error:
                    st.warning(f"Regressor prediction failed: {reg_error}")
                    # Fallback to estimated value based on historical data
                    state_data = df[df['state'] == state]
                    aqi_prediction = state_data['aqi_value'].mean()
                    status_from_aqi = get_aqi_status(aqi_prediction)
                
                try:
                    status_prediction = models['xgb_classifier'].predict(input_data)[0]
                    status_decoded = models['status_encoder'].inverse_transform([status_prediction])[0]
                except Exception as clf_error:
                    st.warning(f"Classifier prediction failed: {clf_error}")
                    status_decoded = status_from_aqi
                
                # Display results
                st.success("✅ Prediction Complete!")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Predicted AQI",
                        f"{aqi_prediction:.1f}",
                        delta=None,
                        delta_color="normal"
                    )
                
                with col2:
                    st.metric(
                        "Status (Regressor)",
                        status_from_aqi,
                        delta=None
                    )
                
                with col3:
                    st.metric(
                        "Status (Classifier)",
                        status_decoded,
                        delta=None
                    )
                
                # Visual representation
                st.subheader("🎨 AQI Visualization")
                
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number+delta",
                    value = aqi_prediction,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "AQI Value"},
                    delta = {'reference': 100},
                    gauge = {
                        'axis': {'range': [None, 500]},
                        'bar': {'color': get_aqi_color(aqi_prediction)},
                        'steps': [
                            {'range': [0, 50], 'color': "lightgray"},
                            {'range': [50, 100], 'color': "lightgray"},
                            {'range': [100, 200], 'color': "lightgray"},
                            {'range': [200, 300], 'color': "lightgray"},
                            {'range': [300, 400], 'color': "lightgray"},
                            {'range': [400, 500], 'color': "lightgray"}
                        ],
                        'threshold': {
                            'line': {'color': "red", 'width': 4},
                            'thickness': 0.75,
                            'value': 300
                        }
                    }
                ))
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Health recommendations
                st.subheader("🏥 Health Recommendations")
                
                if aqi_prediction <= 50:
                    st.success("✅ **Good Air Quality** - Safe for outdoor activities")
                elif aqi_prediction <= 100:
                    st.info("ℹ️ **Satisfactory** - Generally safe, sensitive individuals may experience minor issues")
                elif aqi_prediction <= 200:
                    st.warning("⚠️ **Moderate** - Sensitive groups should limit prolonged outdoor activities")
                elif aqi_prediction <= 300:
                    st.error("🚨 **Poor** - Everyone should reduce outdoor activities")
                else:
                    st.error("🚨🚨 **Very Poor/Severe** - Avoid all outdoor activities")
                
            except Exception as e:
                st.error(f"❌ Prediction failed: {str(e)}")

with tab2:
    st.header("📈 Multi-Day AQI Forecast")
    
    st.info("ℹ️ This feature uses the LSTM model to forecast AQI values based on historical patterns")
    
    if st.button("🔮 Generate Forecast", type="primary", use_container_width=True):
        with st.spinner("Generating forecast..."):
            forecast_df, error = forecast_with_lstm(state, forecast_days)
            
            if error:
                st.error(f"❌ Forecast failed: {error}")
            else:
                st.success("✅ Forecast Generated Successfully!")
                
                # Summary metrics
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Average AQI", f"{forecast_df['aqi_value'].mean():.1f}")
                with col2:
                    st.metric("Max AQI", f"{forecast_df['aqi_value'].max():.1f}")
                with col3:
                    st.metric("Min AQI", f"{forecast_df['aqi_value'].min():.1f}")
                with col4:
                    st.metric("Forecast Days", len(forecast_df))
                
                # Forecast table
                st.subheader("📅 Detailed Forecast")
                
                # Add color coding
                def color_aqi_row(row):
                    color = get_aqi_color(row['aqi_value'])
                    return [f'background-color: {color}'] * len(row)
                
                styled_df = forecast_df.style.apply(color_aqi_row, axis=1)
                st.dataframe(styled_df, use_container_width=True)
                
                # Line chart
                st.subheader("📈 AQI Trend")
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=forecast_df['date'],
                    y=forecast_df['aqi_value'],
                    mode='lines+markers',
                    name='AQI Forecast',
                    line=dict(color='blue', width=3),
                    marker=dict(size=8)
                ))
                
                fig.add_hline(y=100, line_dash="dash", line_color="orange", annotation_text="Moderate Threshold")
                fig.add_hline(y=200, line_dash="dash", line_color="red", annotation_text="Poor Threshold")
                
                fig.update_layout(
                    title=f"AQI Forecast for {state}",
                    xaxis_title="Date",
                    yaxis_title="AQI Value",
                    hovermode='x unified'
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Status distribution
                st.subheader("📊 Status Distribution")
                
                status_counts = forecast_df['status'].value_counts()
                
                fig_pie = go.Figure(data=[go.Pie(
                    labels=status_counts.index,
                    values=status_counts.values,
                    hole=0.3
                )])
                
                fig_pie.update_layout(title="Forecast Status Distribution")
                st.plotly_chart(fig_pie, use_container_width=True)

with tab3:
    st.header("📊 Model Performance Comparison")
    
    st.subheader("🤖 Available Models")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("""
        **XGBoost Regressor**
        - Predicts AQI values
        - R² Score: ~0.77
        - RMSE: ~34.3
        """)
    
    with col2:
        st.info("""
        **XGBoost Classifier**
        - Predicts AQI status
        - Accuracy: ~67%
        - 6 status categories
        """)
    
    with col3:
        st.info("""
        **LSTM Neural Network**
        - Time series forecasting
        - 30-day sequence input
        - Multi-step prediction
        """)
    
    st.subheader("📈 Model Usage Statistics")
    
    # Create sample performance comparison
    performance_data = {
        'Model': ['XGBoost Regressor', 'XGBoost Classifier', 'LSTM Forecast'],
        'Metric': ['R² Score', 'Accuracy', 'RMSE'],
        'Value': [0.77, 0.67, 36.85],
        'Type': ['Higher Better', 'Higher Better', 'Lower Better']
    }
    
    perf_df = pd.DataFrame(performance_data)
    st.dataframe(perf_df, use_container_width=True)
    
    st.subheader("🎯 Model Selection Guide")
    
    st.markdown("""
    ### When to use each model:
    
    **XGBoost Regressor:**
    - Need precise AQI values
    - Single day predictions
    - When numerical accuracy is important
    
    **XGBoost Classifier:**
    - Need categorical status
    - Health advisory systems
    - When status classification is sufficient
    
    **LSTM Forecast:**
    - Need multi-day predictions
    - Trend analysis
    - Planning for future events
    """)

# -------------------------------
# Footer
# -------------------------------

st.write("---")
st.markdown("""
### 🌍 About This Dashboard
This advanced AQI prediction system uses multiple machine learning models to provide accurate air quality predictions and forecasts. 
The system combines XGBoost models for single-day predictions and LSTM neural networks for multi-day forecasting.
""")

st.caption("Developed with Machine Learning | Powered by XGBoost & LSTM | Real-time AQI Analysis")