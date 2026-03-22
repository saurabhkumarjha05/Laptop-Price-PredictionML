import streamlit as st
import joblib
import numpy as np

# ===========================
# Page Configuration
# ===========================
st.set_page_config(
    page_title="💻 Laptop Price Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===========================
# Load Models & Data
# ===========================
@st.cache_resource
def load_models():
    # Loading the single available pipeline instead of separate rf/voting ones
    pipe = joblib.load("pipe_joblib.pkl")
    df = joblib.load("df_joblib.pkl")
    return pipe, df

try:
    pipe, df = load_models()
except Exception as e:
    st.error(f"Error loading models: {e}")
    st.stop()

# ===========================
# Custom CSS for professional UI/UX
# ===========================
st.markdown("""
<style>
/* Base theme */
.stApp {
    background: linear-gradient(135deg, #0f172a 0%, #3b0764 50%, #0369a1 100%);
    color: white;
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
h1, h2, h3 {
    color: #7dd3fc !important;
}
div.stButton > button:first-child {
    background: linear-gradient(135deg, #a855f7, #38bdf8);
    color: white;
    font-weight: bold;
    border-radius: 10px;
    padding: 10px 20px;
    border: none;
    box-shadow: 0 4px 6px rgba(0,0,0,0.3);
}
div.stButton > button:first-child:hover {
    background: linear-gradient(135deg, #9333ea, #0ea5e9);
    transform: scale(1.05);
    transition: all 0.3s ease-in-out;
    box-shadow: 0 6px 12px rgba(0,0,0,0.4);
}
</style>
""", unsafe_allow_html=True)

# ===========================
# Header
# ===========================
st.markdown("<h1 style='text-align:center;'>💻 Laptop Price Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:18px;'>Professional interface with interactive prediction and futuristic design.</p>", unsafe_allow_html=True)
st.write("---")

# ===========================
# Sidebar Inputs
# ===========================
st.sidebar.header("Configure Your Laptop")

company = st.sidebar.selectbox("Brand", df['Company'].unique())
type_laptop = st.sidebar.selectbox("Type", df['TypeName'].unique())
ram = st.sidebar.selectbox("RAM (GB)", [2,4,6,8,12,16,24,32,64])
weight = st.sidebar.number_input("Weight (kg)", min_value=0.5, max_value=5.0, step=0.1)
touchscreen = st.sidebar.selectbox("Touchscreen", ["No","Yes"])
ips = st.sidebar.selectbox("IPS Panel", ["No","Yes"])
screen_size = st.sidebar.slider("Screen Size (inches)", 10.0, 18.0, 13.0)
resolution = st.sidebar.selectbox("Screen Resolution", [
    '1920x1080','1366x768','1600x900','3840x2160','3200x1800',
    '2880x1800','2560x1600','2560x1440','2304x1440'
])
cpu = st.sidebar.selectbox("CPU", df['Cpu brand'].unique())
hdd = st.sidebar.selectbox("HDD (GB)", [0,128,256,512,1024,2048])
ssd = st.sidebar.selectbox("SSD (GB)", [0,8,128,256,512,1024])
gpu = st.sidebar.selectbox("GPU", df['Gpu brand'].unique())
os = st.sidebar.selectbox("Operating System", df['os'].unique())

# ===========================
# Prediction Button
# ===========================
if st.sidebar.button("🚀 Predict Price"):
    # Encode categorical features
    touchscreen_val = 1 if touchscreen == "Yes" else 0
    ips_val = 1 if ips == "Yes" else 0
    X_res, Y_res = map(int, resolution.split("x"))
    ppi = ((X_res**2 + Y_res**2)**0.5)/screen_size

    # Arrange features in the same order as trained pipeline
    query = np.array([company, type_laptop, ram, weight, touchscreen_val, ips_val,
                      ppi, cpu, hdd, ssd, gpu, os]).reshape(1, -1)

    # ---------------------------
    # Predict
    # ---------------------------
    try:
        predicted_price = np.exp(pipe.predict(query)[0])  

        # ===========================
        # Display prediction
        # ===========================
        st.markdown(f"""
        <div style='
            background: linear-gradient(135deg, rgba(168, 85, 247, 0.9), rgba(56, 189, 248, 0.9));
            padding: 25px;
            border-radius: 15px;
            text-align:center;
            font-size: 28px;
            font-weight: bold;
            color: #ffffff;
            margin: 20px auto;
            width: 70%;
            box-shadow: 0 8px 16px rgba(0,0,0,0.3);
        '>💰 Predicted Price: ₹ {int(predicted_price):,}</div>
        """, unsafe_allow_html=True)
    except Exception as e:
        st.error(f"Error during prediction: {e}")

# ===========================
# Footer Tips
# ===========================
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align:center; color:#7dd3fc;'>Why Choose This Predictor?</h3>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; font-size: 16px; color: #e2e8f0;'>
    <ul style='list-style-type: none; padding: 0;'>
        <li style='margin-bottom: 8px;'>✨ <b>High Accuracy:</b> Powered by advanced ML pipelines trained on real market data.</li>
        <li style='margin-bottom: 8px;'>⚡ <b>Real-Time Execution:</b> Get instant price estimates as you adjust your desired specifications.</li>
        <li style='margin-bottom: 8px;'>🎨 <b>Modern UI/UX:</b> Designed with an elegant sky-blue and purple aesthetic for a premium feel.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ===========================
# Footer
# ===========================
st.markdown("""
<div style='text-align: center; margin-top: 50px; font-size: 15px;'>
    Made By <b>Saurabh Kumar Jha</b> | Btech CSE 2nd Year | ML Task 05
</div>
""", unsafe_allow_html=True)
