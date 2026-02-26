import streamlit as st
import requests
import pandas as pd

# --- CONFIGURATION ---
API_URL = "http://127.0.0.1:8000/trigger_mmi"

st.set_page_config(page_title="Control Coverage App", layout="wide")
st.title("Control Coverage App")

# --- SIDEBAR INPUTS ---
with st.sidebar:
    st.header("Settings")
    # Using number_input ensures we send an 'int' to FastAPI
    records = st.number_input("Past years of records", min_value=1, max_value=6, value=6)
    # Using text_input for the 'str' identifier
    control_code = st.text_input("control code", value="CID-101")
    
    submit_button = st.button("Fetch Data", type="primary")

# --- MAIN LOGIC ---
if submit_button:
    # Construct the JSON payload exactly as FastAPI expects
    payload = {
        "record_upto": records,
        "controlID": control_code
    }
    
    try:
        with st.spinner("Processing..."):
            response = requests.post(API_URL, json=payload)
        
        if response.status_code == 200:
            st.success("Data processed successfully!")
            data = response.json()
            
            if data:
                st.success(f"Successfully retrieved {len(data)} records.")
                
                # Displaying the scrollable table
                # use_container_width makes it look great on all screens
                st.dataframe(data, width='stretch', height=500)
            else:
                st.warning("The API returned an empty list. Try different parameters.")
        
        else:
            st.error(f"Backend Error ({response.status_code}): {response.text}")

    except requests.exceptions.ConnectionError:
        st.error("Connection Failed. Is your FastAPI server running at the correct URL?")

# --- FOOTER ---
else:
    st.info("Adjust the settings in the sidebar and click 'Fetch Data' to begin.")