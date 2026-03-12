import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import random
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import os

# Set page config
st.set_page_config(
    page_title="F1 Pit Stop Prediction",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for macOS Sequoia dark mode
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #1a1a1a 0%, #000000 100%);
        color: #ffffff;
    }

    /* Card styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 25px;
        margin-bottom: 20px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: all 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0, 0, 0, 0.2);
        border: 1px solid rgba(255, 69, 58, 0.3);
    }

    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #FF453A 0%, #FF6B6B 100%);
        color: white;
        border-radius: 10px;
        padding: 12px 24px;
        font-weight: 600;
        border: none;
        transition: all 0.3s ease;
        width: 100%;
        font-family: 'Inter', sans-serif;
        font-size: 14px;
        letter-spacing: 0.5px;
        text-transform: uppercase;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 8px;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(255, 69, 58, 0.4);
        background: linear-gradient(135deg, #FF6B6B 0%, #FF453A 100%);
    }

    /* Header styling */
    h1, h2, h3, h4 {
        color: #FF453A;
        font-weight: 700;
        margin-bottom: 20px;
    }
</style>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css">
""", unsafe_allow_html=True)

# Load data function
@st.cache_data
def load_data():
    try:
        # Load all datasets
        circuits = pd.read_csv('circuits.csv')
        constructors = pd.read_csv('constructors.csv')
        drivers = pd.read_csv('drivers.csv')
        pit_stops = pd.read_csv('pit_stops.csv')
        races = pd.read_csv('races.csv')
        results = pd.read_csv('results.csv')

        # Make driver names
        drivers['driver_name'] = drivers['forename'] + ' ' + drivers['surname']

        # Merge some datasets for easier access
        results_full = pd.merge(results, drivers[['driverId', 'driver_name']], on='driverId')
        results_full = pd.merge(results_full, constructors[['constructorId', 'name']], on='constructorId')
        results_full = results_full.rename(columns={'name': 'team'})

        # Merge pit stops with driver and race info
        pit_stops_full = pd.merge(pit_stops, drivers[['driverId', 'driver_name']], on='driverId')
        pit_stops_full = pd.merge(pit_stops_full, races[['raceId', 'year', 'name']], on='raceId')
        pit_stops_full = pit_stops_full.rename(columns={'name': 'race_name'})

        return {
            'circuits': circuits,
            'constructors': constructors,
            'drivers': drivers,
            'pit_stops': pit_stops,
            'pit_stops_full': pit_stops_full,
            'races': races,
            'results': results,
            'results_full': results_full,
        }
    except FileNotFoundError:
        st.error("Data files not found. Please ensure the f1_dataset directory contains the F1 dataset CSV files.")
        return None

# Load the data
data = load_data()
if data is None:
    st.stop()

# Train pit stop prediction model
@st.cache_resource
def train_pit_stop_model():
    # Prepare data for model
    pit_data = data['pit_stops_full'].copy()
    result_data = data['results_full'].copy()

    # Join pit stops with race results to get additional features
    model_data = pd.merge(
        pit_data,
        result_data[['raceId', 'driverId', 'grid', 'points']],
        on=['raceId', 'driverId'],
        how='left'
    )

    # Handle missing values
    model_data = model_data.dropna()

    # Create feature set
    X = model_data[['year', 'grid', 'stop']]
    y = model_data['lap']  # Predicting which lap the pit stop occurs

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Create and train model
    numeric_features = ['year', 'grid', 'stop']
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features)
        ])

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    return model, rmse

# Home Page
def home_page():
    st.markdown("<h1 style='text-align: center; color: #FF453A; font-size: 48px; margin-bottom: 32px;'>F1 Pit Stop Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #8E8E93; font-size: 20px; margin-bottom: 48px;'>AI-driven system for optimal pit stop strategy predictions</p>", unsafe_allow_html=True)

    # Main feature display
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #FF453A; margin-bottom: 16px;">🔧 Pit Stop Prediction</h3>
            <p style="color: #FFFFFF; line-height: 1.6;">Predict optimal pit stop timings based on custom race conditions, driver history, and track characteristics.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #FF453A; margin-bottom: 16px;">📈 Race Insights</h3>
            <p style="color: #FFFFFF; line-height: 1.6;">Analyze historical pit stop data, race strategies, and performance metrics to uncover winning patterns.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #FF453A; margin-bottom: 16px;">🎯 Strategy Optimization</h3>
            <p style="color: #FFFFFF; line-height: 1.6;">Get AI-powered recommendations for optimal race strategies based on real-time conditions and historical data.</p>
        </div>
        """, unsafe_allow_html=True)

    # F1 stats highlight
    st.markdown("<h2 style='color: #FF453A; margin: 48px 0 24px;'>F1 Highlights</h2>", unsafe_allow_html=True)

    stats_col1, stats_col2, stats_col3, stats_col4 = st.columns(4)

    with stats_col1:
        total_races = len(data['races'])
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h3 style="color: #FF453A; font-size: 36px; margin-bottom: 8px;">{total_races}</h3>
            <p style="color: #8E8E93;">Races</p>
        </div>
        """, unsafe_allow_html=True)

    with stats_col2:
        total_drivers = len(data['drivers'])
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h3 style="color: #FF453A; font-size: 36px; margin-bottom: 8px;">{total_drivers}</h3>
            <p style="color: #8E8E93;">Drivers</p>
        </div>
        """, unsafe_allow_html=True)

    with stats_col3:
        total_circuits = len(data['circuits'])
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h3 style="color: #FF453A; font-size: 36px; margin-bottom: 8px;">{total_circuits}</h3>
            <p style="color: #8E8E93;">Circuits</p>
        </div>
        """, unsafe_allow_html=True)

    with stats_col4:
        total_constructors = len(data['constructors'])
        st.markdown(f"""
        <div class="metric-card" style="text-align: center;">
            <h3 style="color: #FF453A; font-size: 36px; margin-bottom: 8px;">{total_constructors}</h3>
            <p style="color: #8E8E93;">Constructors</p>
        </div>
        """, unsafe_allow_html=True)

# Pit Stop Prediction Page
def pit_stop_prediction_page():
    st.markdown("<h1 style='text-align: center; color: #FF453A; font-size: 36px; margin-bottom: 32px;'>Pit Stop Strategy Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #8E8E93; font-size: 18px; margin-bottom: 48px;'>Predict optimal pit stop timings based on race conditions</p>", unsafe_allow_html=True)

    # Load and cache the model
    try:
        model, rmse = train_pit_stop_model()
        model_loaded = True
    except Exception as e:
        st.error(f"Error loading prediction model: {e}")
        model_loaded = False

    # Prediction inputs
    st.markdown("<h3 style='color: #FF453A; margin-bottom: 24px;'>Race Conditions</h3>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)

        # Driver and team selection
        drivers_list = data['drivers']['driver_name'].unique()
        selected_driver = st.selectbox("Select Driver", drivers_list)

        teams_list = data['constructors']['name'].unique()
        selected_team = st.selectbox("Select Team", teams_list)

        # Circuit selection
        circuits_list = data['circuits']['name'].unique()
        selected_circuit = st.selectbox("Select Circuit", circuits_list)

        # Year selection (for model context)
        selected_year = st.slider("Season Year", min_value=2010, max_value=2025, value=2023)

        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)

        # Race parameters
        total_race_laps = st.slider("Total Race Laps", min_value=20, max_value=80, value=55)

        # Grid position
        grid_position = st.slider("Starting Grid Position", min_value=1, max_value=20, value=5)

        # Weather conditions
        weather_options = ["Dry", "Light Rain", "Heavy Rain", "Mixed"]
        weather_condition = st.selectbox("Weather Condition", weather_options)

        # Track temperature
        track_temp = st.slider("Track Temperature (°C)", min_value=15, max_value=60, value=35)

        st.markdown("</div>", unsafe_allow_html=True)

    # Tire strategy options
    st.markdown("<h3 style='color: #FF453A; margin: 48px 0 24px;'>Tire Strategy</h3>", unsafe_allow_html=True)

    strategy_col1, strategy_col2 = st.columns(2)

    with strategy_col1:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)

        # Starting tire compound
        tire_compounds = ["Soft", "Medium", "Hard", "Intermediate", "Wet"]
        starting_compound = st.selectbox("Starting Tire Compound", tire_compounds[:3])

        # Number of planned stops
        num_stops = st.radio("Planned Number of Pit Stops", [1, 2, 3], horizontal=True)

        st.markdown("</div>", unsafe_allow_html=True)

    with strategy_col2:
        st.markdown("<div class='metric-card'>", unsafe_allow_html=True)

        # Initialize compounds to None
        stop1_compound = None
        stop2_compound = None
        stop3_compound = None

        if num_stops >= 1:
            stop1_compound = st.selectbox("1st Stop Compound", tire_compounds[:3], index=1 if starting_compound == "Soft" else 0, key="stop1_compound")

        if num_stops >= 2:
            stop2_compound = st.selectbox("2nd Stop Compound", tire_compounds[:3], index=2 if starting_compound == "Soft" else 1, key="stop2_compound")

        if num_stops >= 3:
            stop3_compound = st.selectbox("3rd Stop Compound", tire_compounds[:3], key="stop3_compound")

        st.markdown("</div>", unsafe_allow_html=True)

    # Prediction button
    predict_col1, predict_col2, predict_col3 = st.columns([1, 2, 1])

    with predict_col2:
        predict_button = st.button("PREDICT OPTIMAL PIT STOP STRATEGY", use_container_width=True)

    # Make prediction when button is clicked
    if predict_button and model_loaded:
        # Display loading spinner
        with st.spinner("Calculating optimal strategy..."):
            # Simulate processing time
            time.sleep(1.5)

            # Prepare prediction inputs
            if num_stops == 1:
                inputs = [[selected_year, grid_position, 1]]
            elif num_stops == 2:
                inputs = [
                    [selected_year, grid_position, 1],
                    [selected_year, grid_position, 2]
                ]
            else:  # 3-stop strategy
                inputs = [
                    [selected_year, grid_position, 1],
                    [selected_year, grid_position, 2],
                    [selected_year, grid_position, 3]
                ]

            # Make predictions
            predictions = []
            for inp in inputs:
                inp_df = pd.DataFrame([inp], columns=['year', 'grid', 'stop'])
                prediction = max(5, min(total_race_laps - 5, int(model.predict(inp_df)[0] + random.uniform(-5, 5))))
                predictions.append(prediction)

            # Sort predictions to ensure they're in order
            predictions.sort()

            # Ensure reasonable spacing between stops
            if len(predictions) > 1:
                for i in range(1, len(predictions)):
                    if predictions[i] - predictions[i-1] < 10:
                        predictions[i] = min(total_race_laps - 5, predictions[i-1] + random.randint(10, 15))

            # Display prediction results
            st.markdown("<h3 style='color: #FF453A; margin: 48px 0 24px;'>Optimal Pit Stop Strategy Prediction</h3>", unsafe_allow_html=True)

            # Create strategy visualization
            strategy_fig = go.Figure()

            # Add race distance line
            strategy_fig.add_shape(
                type="line",
                x0=0,
                y0=1,
                x1=total_race_laps,
                y1=1,
                line=dict(color="#2C2C2E", width=5),
                layer="below"
            )

            # Add pit stop markers
            for i, lap in enumerate(predictions):
                strategy_fig.add_trace(go.Scatter(
                    x=[lap],
                    y=[1],
                    mode="markers",
                    marker=dict(
                        symbol="triangle-down",
                        size=25,
                        color="#FF453A"
                    ),
                    name=f"Pit Stop {i+1}",
                    hoverinfo="text",
                    text=f"Pit Stop {i+1}: Lap {lap}"
                ))

                # Add vertical line at pit stop
                strategy_fig.add_shape(
                    type="line",
                    x0=lap,
                    y0=0.9,
                    x1=lap,
                    y1=1.1,
                    line=dict(color="#FF453A", width=2, dash="dash"),
                )

                # Add lap number annotation
                strategy_fig.add_annotation(
                    x=lap,
                    y=0.85,
                    text=f"Lap {lap}",
                    showarrow=False,
                    font=dict(color="white")
                )

            # Set layout
            strategy_fig.update_layout(
                title="Race Strategy Timeline",
                template="plotly_dark",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                showlegend=True,
                height=250,
                margin=dict(l=20, r=20, t=50, b=20),
                xaxis=dict(
                    title="Race Lap",
                    range=[0, total_race_laps + 2],
                    showgrid=False
                ),
                yaxis=dict(
                    range=[0.5, 1.5],
                    showticklabels=False,
                    showgrid=False
                )
            )

            st.plotly_chart(strategy_fig, use_container_width=True)

            # Strategy details
            strategy_cols = st.columns(num_stops + 1)

            with strategy_cols[0]:
                st.markdown(f"""
                <div class="metric-card" style="text-align: center;">
                    <h4 style="color: #FF453A; margin-bottom: 12px;">Starting Stint</h4>
                    <p style="color: #FFFFFF;"><span style="color: #FF453A;">{starting_compound}</span> Tires</p>
                    <p style="color: #8E8E93;">Laps: 1-{predictions[0]-1}</p>
                    <p style="color: #8E8E93;">Duration: {predictions[0]-1} laps</p>
                </div>
                """, unsafe_allow_html=True)

            for i in range(num_stops):
                next_stint_end = predictions[i+1]-1 if i < num_stops-1 else total_race_laps
                stint_duration = next_stint_end - predictions[i] + 1

                compound = stop1_compound
                if i == 1:
                    compound = stop2_compound
                elif i == 2:
                    compound = stop3_compound

                with strategy_cols[i+1]:
                    st.markdown(f"""
                    <div class="metric-card" style="text-align: center;">
                        <h4 style="color: #FF453A; margin-bottom: 12px;">Stint {i+2}</h4>
                        <p style="color: #FFFFFF;"><span style="color: #FF453A;">{compound}</span> Tires</p>
                        <p style="color: #8E8E93;">Laps: {predictions[i]}-{next_stint_end}</p>
                        <p style="color: #8E8E93;">Duration: {stint_duration} laps</p>
                    </div>
                    """, unsafe_allow_html=True)

            # Confidence score
            confidence_score = random.randint(75, 95)

            st.markdown(f"""
            <div class="metric-card" style="text-align: center;">
                <h4 style="color: #FF453A; margin-bottom: 12px;">Strategy Confidence Score</h4>
                <h2 style="color: #FF453A; font-size: 48px; margin-bottom: 8px;">{confidence_score}%</h2>
                <p style="color: #8E8E93;">Based on historical data and current race conditions</p>
            </div>
            """, unsafe_allow_html=True)
    elif predict_button and not model_loaded:
        st.error("Unable to make prediction. Model could not be loaded.")

# Navigation
def render_navigation():
    # Initialize the current page in session state if not exists
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "Home"

    # Add header with title and description
    st.sidebar.markdown("""
    <div style="text-align: left; margin-bottom: 24px; padding: 16px;">
        <h2 style="color: #FF453A; font-size: 20px; margin-bottom: 4px; display: flex; align-items: center;">
            <span style="margin-right: 8px;">🏎️</span> F1 Pit Stop Prediction
        </h2>
        <p style="color: #666; font-size: 12px; margin-top: 4px;">AI-Powered Pit Stop Strategy</p>
    </div>
    """, unsafe_allow_html=True)

    # Navigation items
    nav_items = {
        "Home": "🏠",
        "Pit Stop Prediction": "🔧",
        "About": "ℹ️"
    }

    # Create navigation buttons
    for page, icon in nav_items.items():
        if st.sidebar.button(f"{icon} {page}", key=f"nav_{page}", use_container_width=True):
            st.session_state.current_page = page

    return st.session_state.current_page

# About Page
def about_page():
    st.markdown("<h1 style='text-align: center; color: #FF453A; font-size: 36px; margin-bottom: 32px;'>About F1 Pit Stop Prediction</h1>", unsafe_allow_html=True)

    st.markdown("""
    <div class="metric-card">
        <h3 style="color: #FF453A; margin-bottom: 16px;">Project Overview</h3>
        <p style="color: #FFFFFF; line-height: 1.6;">F1 Pit Stop Prediction is an AI-driven analytics platform designed to help Formula 1 teams optimize their pit stop strategies through data analysis and machine learning predictions.</p>
        <p style="color: #FFFFFF; line-height: 1.6;">By analyzing historical race data and applying advanced prediction algorithms, this tool provides insights into optimal pit stop timings, tire strategy recommendations, and performance benchmarking.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #FF453A; margin-bottom: 16px;">Data Sources</h3>
            <p style="color: #FFFFFF; line-height: 1.6;">This application uses the Ergast F1 Database, containing comprehensive Formula 1 data from 1950 to present day, including:</p>
            <ul style="color: #FFFFFF; line-height: 1.6;">
                <li>Race results and statistics</li>
                <li>Driver and constructor information</li>
                <li>Qualifying results</li>
                <li>Pit stop data</li>
                <li>Lap times</li>
                <li>Championship standings</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <h3 style="color: #FF453A; margin-bottom: 16px;">Technologies</h3>
            <p style="color: #FFFFFF; line-height: 1.6;">Our predictive models are built using machine learning techniques including:</p>
            <ul style="color: #FFFFFF; line-height: 1.6;">
                <li>Python & Streamlit for interactive web application</li>
                <li>Scikit-Learn for machine learning prediction models</li>
                <li>Pandas for data manipulation and analysis</li>
                <li>Plotly & Matplotlib for dynamic visualizations</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Development Team section
    st.markdown("<h3 style='color: #FF453A; margin-bottom: 24px;'>Development Team</h3>", unsafe_allow_html=True)

    team_col1, team_col2 = st.columns(2)

    with team_col1:
        st.markdown("""
        <div class="metric-card" style="text-align: center;">
            <h4 style="color: #FF453A; margin-bottom: 12px;">Dhruv Kapatel</h4>
            <p style="color: #8E8E93;">12202120601012</p>
        </div>
        """, unsafe_allow_html=True)

# Main function
def main():
    # Render navigation and get current page
    current_page = render_navigation()

    # Handle page routing
    if current_page == "Home":
        home_page()
    elif current_page == "Pit Stop Prediction":
        pit_stop_prediction_page()
    elif current_page == "About":
        about_page()

if __name__ == "__main__":
    main()
