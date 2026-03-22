Laptop Price Prediction
Overview

This Streamlit app predicts the price of a laptop based on its specifications.
The app uses a Random Forest regression model and provides a simple, user-friendly interface.

Features
Predict laptop price in Indian Rupees (₹).
Interactive inputs for:
Brand, Type, RAM, Weight, Touchscreen, IPS
Screen Size, Resolution, CPU, HDD, SSD, GPU, OS
Automatic calculation of PPI (pixels per inch) for the screen.
Clean and professional display of predicted price.
Safe input-to-model feature mapping ensures accurate predictions.
Installation
Clone the repository:
git clone <your-repo-link>
cd <repo-folder>
Install required packages:
pip install -r requirements.txt

Or manually:

pip install streamlit numpy pandas scikit-learn xgboost joblib
Usage
Ensure the trained model and processed dataframe are present in the folder:
pipe_rf_joblib.pkl   # Trained Random Forest pipeline
df_joblib.pkl        # Processed DataFrame for dropdowns
Run the Streamlit app:
streamlit run app.py
Use the sidebar to select laptop specifications.
Click Predict Price to see the predicted price in ₹.

Folder Structure

Laptop-Price-Predictor/

│

├── app.py               # Streamlit app code

├── pipe_rf_joblib.pkl   # Trained Random Forest pipeline

├── df_joblib.pkl        # Processed dataframe for dropdowns

├── requirements.txt     # Python dependencies

└── README.md            # This file


Notes
Ensure the feature order matches the trained pipeline, otherwise predictions may fail.
Only use valid dropdown/selectbox values to avoid errors.
Predictions are made using the Random Forest model for reliability.
License

Open-source and free for educational and personal use.
