import streamlit as st
import joblib
import numpy as np
import folium
from streamlit_folium import st_folium
from geopy.distance import geodesic

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    return joblib.load("ride_demand_model.pkl")

model = load_model()

# =========================
# PAGE TITLE
# =========================
st.title("Smart Driver Allocation & Ride Demand Prediction System")

st.write(
    "AI-powered vehicle hiring system using Machine Learning "
    "for ride demand prediction and intelligent driver allocation."
)

# =========================
# RIDE DEMAND PREDICTION
# =========================
st.header("Ride Demand Prediction")

hour = st.slider("Select Hour", 0, 23, 12)
day = st.slider("Select Day", 1, 31, 1)
weekday = st.slider("Select Weekday", 0, 6, 0)

input_data = np.array([[hour, day, weekday]])
prediction = model.predict(input_data)

st.success(
    f"Predicted Ride Demand: {prediction[0]:.2f}"
)

# =========================
# SESSION STATE
# =========================
if "nearest_driver" not in st.session_state:
    st.session_state.nearest_driver = None

if "distance" not in st.session_state:
    st.session_state.distance = None

if "customer_lat" not in st.session_state:
    st.session_state.customer_lat = 40.7580

if "customer_lon" not in st.session_state:
    st.session_state.customer_lon = -73.9855

# =========================
# DRIVER ALLOCATION
# =========================
st.header("Nearest Driver Allocation")

with st.form("driver_form"):

    customer_lat = st.number_input(
        "Customer Latitude",
        value=40.7580
    )

    customer_lon = st.number_input(
        "Customer Longitude",
        value=-73.9855
    )

    submit = st.form_submit_button(
        "Find Driver"
    )

# =========================
# FIND DRIVER
# =========================
if submit:

    drivers = [
        {
            "name": "Driver A",
            "lat": 40.7530,
            "lon": -73.9820
        },
        {
            "name": "Driver B",
            "lat": 40.7640,
            "lon": -73.9730
        },
        {
            "name": "Driver C",
            "lat": 40.7490,
            "lon": -73.9900
        }
    ]

    customer_location = (
        customer_lat,
        customer_lon
    )

    nearest_driver = min(
        drivers,
        key=lambda driver: geodesic(
            customer_location,
            (
                driver["lat"],
                driver["lon"]
            )
        ).km
    )

    distance = geodesic(
        customer_location,
        (
            nearest_driver["lat"],
            nearest_driver["lon"]
        )
    ).km

    st.session_state.nearest_driver = nearest_driver
    st.session_state.distance = distance
    st.session_state.customer_lat = customer_lat
    st.session_state.customer_lon = customer_lon

# =========================
# DISPLAY RESULT
# =========================
if st.session_state.nearest_driver is not None:

    nearest_driver = st.session_state.nearest_driver
    distance = st.session_state.distance

    customer_lat = st.session_state.customer_lat
    customer_lon = st.session_state.customer_lon

    st.success(
        f"Allocated Driver: {nearest_driver['name']}"
    )

    st.write(
        f"Distance to Customer: {distance:.2f} km"
    )

    # Driver Details
    st.subheader("Driver Details")

    st.write(
        f"Driver Name: {nearest_driver['name']}"
    )

    st.write(
        "Driver Status: Available"
    )

    st.write(
        "Estimated Arrival Time: 5 Minutes"
    )

    # Map
    m = folium.Map(
        location=[
            customer_lat,
            customer_lon
        ],
        zoom_start=14
    )

    # Customer Marker
    folium.Marker(
        [
            customer_lat,
            customer_lon
        ],
        tooltip="Customer Location",
        icon=folium.Icon(
            color="blue"
        )
    ).add_to(m)

    # Driver Marker
    folium.Marker(
        [
            nearest_driver["lat"],
            nearest_driver["lon"]
        ],
        tooltip=nearest_driver["name"],
        icon=folium.Icon(
            color="red"
        )
    ).add_to(m)

    # Route Line
    folium.PolyLine(
        [
            [
                customer_lat,
                customer_lon
            ],
            [
                nearest_driver["lat"],
                nearest_driver["lon"]
            ]
        ],
        color="green",
        weight=4
    ).add_to(m)

    st_folium(
        m,
        width=700,
        height=500
    )

# =========================
# CONCLUSION
# =========================
st.subheader("Conclusion")

st.write(
    "This system uses Machine Learning to predict ride demand "
    "and Geospatial Analysis to allocate the nearest available driver. "
    "The solution helps reduce passenger waiting time and improves "
    "overall ride allocation efficiency."
)

# =========================
# FOOTER
# =========================
st.markdown("---")

st.write(
    "Developed using Machine Learning, Streamlit, Folium, and Geospatial Driver Allocation."
)