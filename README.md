# 🌍 Air Quality Index (AQI) Prediction and Forecasting System

A comprehensive machine learning project for predicting and forecasting Air Quality Index values across different regions in India using historical air quality data.

## 📋 Project Overview

This project develops a sophisticated AQI prediction system that leverages machine learning algorithms to forecast air quality based on various environmental and temporal factors. The system includes both single-day predictions and multi-day forecasting capabilities, presented through an interactive Streamlit dashboard.

## 🎯 Key Features

- **Real-time AQI Prediction**: Predict AQI values for any location and date
- **Multi-day Forecasting**: Forecast AQI trends for up to 30 days
- **Interactive Dashboard**: User-friendly Streamlit interface
- **Health Recommendations**: Personalized health advice based on AQI levels
- **Comprehensive Data Analysis**: Extensive exploratory data analysis and visualization
- **Multiple ML Models**: Comparison of various regression algorithms

## 📊 Dataset

The project uses a comprehensive AQI dataset (`aqi.csv`) containing:
- **235,785 records** of air quality measurements
- **Geographic Coverage**: 30+ states and union territories across India
- **Time Period**: April 2022 to April 2025
- **Features**:
  - State and Area information
  - Number of monitoring stations
  - Prominent pollutants (PM2.5, PM10, CO, O3, NO2, etc.)
  - AQI values and air quality status
  - Temporal information (date, season, day of week)

## 🛠️ Technology Stack

### Machine Learning & Data Science
- **Python 3.8+**
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computations
- **Scikit-learn**: Machine learning algorithms and preprocessing
- **Matplotlib & Seaborn**: Data visualization

### Web Application
- **Streamlit**: Interactive web dashboard
- **Pickle**: Model serialization

### Development Environment
- **Jupyter Notebook**: Model development and experimentation
- **Git**: Version control

## 🏗️ Project Structure

```
Air Quality Prediction Project/
├── app.py                 # Streamlit dashboard application
├── model.ipynb           # Jupyter notebook for model development
├── aqi.csv              # Historical AQI dataset
├── aqi_model.pkl        # Trained Random Forest model
├── label_encoders.pkl   # Label encoders for categorical features
├── requirements.txt     # Python dependencies
├── README.md           # Project documentation
└── venv/               # Virtual environment
```

## 🤖 Machine Learning Pipeline

### 1. Data Preprocessing
- **Data Cleaning**: Removed irrelevant columns (`note`, `unit`)
- **Feature Engineering**: 
  - Extracted temporal features (year, month, day, day_of_week)
  - Created seasonal categories (Winter, Summer, Monsoon, Post-Monsoon)
- **Label Encoding**: Encoded categorical variables (state, area, pollutants, season)

### 2. Exploratory Data Analysis
- **Outlier Detection**: Boxplot analysis for AQI values
- **Correlation Analysis**: Heatmap to identify feature relationships
- **Distribution Analysis**: Histogram of AQI values
- **Geographic Analysis**: State-wise AQI distribution

### 3. Feature Engineering
- **Temporal Features**: Year, month, day, day of week
- **Geographic Features**: State and area (encoded)
- **Environmental Features**: Number of monitoring stations, prominent pollutants
- **Seasonal Features**: Season classification

### 4. Model Training and Evaluation

#### Models Tested:
1. **Linear Regression**
   - R² Score: 0.229
   - RMSE: 63.15

2. **Decision Tree Regressor**
   - R² Score: 0.674
   - RMSE: 41.09

3. **Random Forest Regressor** ⭐ (Selected)
   - R² Score: 0.816
   - RMSE: 30.84
   - MAE: 20.56

#### Model Selection:
Random Forest was chosen as the final model due to its superior performance and ability to handle complex non-linear relationships in the data.

### 5. Model Deployment
- **Model Serialization**: Saved trained model using pickle
- **Encoder Preservation**: Stored label encoders for consistent data transformation
- **Streamlit Integration**: Embedded model in interactive dashboard

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd "Air Quality Prediction Project"
```

2. **Create and activate virtual environment**:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Running the Application

1. **Start the Streamlit dashboard**:
```bash
streamlit run app.py
```

2. **Open your browser** and navigate to `http://localhost:8501`

## 📱 Application Features

### Single AQI Prediction
- **Input Parameters**:
  - State and Area selection
  - Number of monitoring stations
  - Prominent pollutant type
  - Date information (year, month, day, day of week)
  - Season classification

- **Output**:
  - Predicted AQI value
  - Air quality status (Good, Satisfactory, Moderate, Poor, Very Poor, Severe)
  - Health recommendations

### Multi-day Forecasting
- **Customizable forecast period** (1-30 days)
- **Detailed forecast table** with color-coded AQI values
- **Trend visualization** using line charts
- **Statistical summary** (average, min, max AQI)
- **Health recommendations** based on forecast trends

### AQI Classification System
| AQI Range | Status | Color | Health Impact |
|-----------|--------|-------|---------------|
| 0-50 | Good | 🟢 Green | Minimal impact |
| 51-100 | Satisfactory | 🟡 Yellow | Minor breathing discomfort |
| 101-200 | Moderate | 🟠 Orange | Breathing discomfort for sensitive groups |
| 201-300 | Poor | 🔴 Red | Respiratory illness for sensitive groups |
| 301-400 | Very Poor | 🟣 Purple | Respiratory illness for all groups |
| 401+ | Severe | ⚫ Maroon | Serious health effects |

## 🔧 Model Architecture

### Feature Set (9 features):
1. **State** (encoded) - Geographic location
2. **Area** (encoded) - Specific region within state
3. **Number of Monitoring Stations** - Infrastructure density
4. **Prominent Pollutant** (encoded) - Primary pollutant type
5. **Year** - Temporal trend
6. **Month** - Seasonal variation
7. **Day** - Daily variation
8. **Day of Week** - Weekly patterns
9. **Season** (encoded) - Seasonal classification

### Random Forest Parameters:
- **n_estimators**: 200 trees
- **random_state**: 42 (for reproducibility)
- **Features**: All 9 engineered features
- **Target**: AQI value (continuous regression)

## 📈 Performance Metrics

### Final Model (Random Forest):
- **R² Score**: 0.816 (81.6% variance explained)
- **RMSE**: 30.84 AQI points
- **MAE**: 20.56 AQI points

### Model Validation:
- **Train-Test Split**: 80-20 ratio
- **Cross-validation**: Implicit in Random Forest
- **Feature Importance**: Available through model feature_importances_

## 🎯 Use Cases

### Public Health:
- **Air Quality Monitoring**: Real-time AQI tracking
- **Health Advisory**: Personalized health recommendations
- **Travel Planning**: Air quality-based travel decisions

### Environmental Management:
- **Pollution Control**: Identify high-risk areas
- **Policy Making**: Data-driven environmental policies
- **Urban Planning**: Infrastructure development decisions

### Research & Academia:
- **Environmental Studies**: Air quality pattern analysis
- **Machine Learning**: Time series forecasting research
- **Data Science**: End-to-end ML pipeline demonstration

## 🔮 Future Enhancements

### Technical Improvements:
- **Deep Learning Models**: LSTM, GRU for time series
- **Real-time Data Integration**: API connections to environmental agencies
- **Geospatial Visualization**: Map-based AQI representation
- **Mobile Application**: Cross-platform mobile app

### Feature Enhancements:
- **Weather Integration**: Temperature, humidity, wind speed
- **Traffic Data**: Vehicle density and traffic patterns
- **Industrial Data Factory emissions and industrial activity
- **Satellite Data**: Remote sensing air quality measurements

### User Experience:
- **Alert System**: Email/SMS notifications for poor air quality
- **Historical Analysis**: Long-term trend analysis
- **Comparative Analysis**: Regional AQI comparisons
- **Multi-language Support**: Support for regional languages

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Central Pollution Control Board (CPCB)** - For providing the AQI dataset
- **National Air Quality Monitoring Programme (NAMP)** - Data collection efforts
- **Streamlit Team** - For the amazing web application framework
- **Scikit-learn Community** - For the comprehensive machine learning library

## 📞 Contact

For any queries or suggestions, please reach out:
- **Project Repository**: [GitHub Repository Link]
- **Email**: [Your Email]
- **LinkedIn**: [Your LinkedIn Profile]

---

**Note**: This project is for educational and research purposes. The predictions should not be used for critical decision-making without validation from official environmental agencies.

**Last Updated**: May 2026
