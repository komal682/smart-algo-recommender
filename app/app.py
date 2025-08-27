import sys
import os
import streamlit as st
import pandas as pd
import altair as alt

# --- Path setup ---
# This correctly finds the project root folder, so we can build reliable paths
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)

from src.predictor import predict_algo
from src.feature_extractor import extract_features
from src.algorithm_runner import measure_all_algorithms


# --- Streamlit App ---

st.set_page_config(layout="wide")
st.title("🚀 Smart Sorting Algorithm Recommender")

st.write("Upload a CSV file with a single column of numbers, and we'll recommend the best sorting algorithm. We'll also show you how other algorithms perform on your specific data!")

uploaded_file = st.file_uploader("📎 Upload your CSV file here", type=["csv"])

if uploaded_file:
    # --- IMPROVEMENT: Robust temporary file handling ---
    # Create a 'temp' directory in the project root if it doesn't exist
    temp_dir = os.path.join(project_root, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    
    # Create a full, reliable path for the temporary file
    temp_path = os.path.join(temp_dir, uploaded_file.name)
    
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Use a spinner to show work is being done
    with st.spinner("Analyzing data and running live performance tests..."):
        # --- 1. Get Prediction ---
        # Make sure your predictor.py also uses robust paths to load "models/model.pkl"
        recommendation = predict_algo(temp_path)

        # --- 2. Run Live Performance Test ---
        data_array = pd.read_csv(temp_path, header=None).values.flatten()
        performance_data = measure_all_algorithms(data_array)

    # --- 3. Display Results ---
    st.header("Results")
    
    col1, col2 = st.columns(2)

    with col1:
        st.success(f"✅ Recommended Algorithm: **{recommendation.capitalize()} Sort**")
        st.write("Our machine learning model analyzed the characteristics of your data and suggests this algorithm for the best performance.")
        
        # Display extracted features
        st.subheader("Data Characteristics")
        size, unique_ratio, sortedness = extract_features(temp_path)
        st.metric(label="🔢 Data Size", value=f"{int(size)} items")
        st.metric(label="✨ Uniqueness Ratio", value=f"{unique_ratio:.2%}")
        st.metric(label="📈 Sortedness", value=f"{sortedness:.2%}")

    with col2:
        st.subheader("Live Performance Comparison")
        st.write("We just timed several common algorithms on *your* uploaded data.")

        # --- Create Performance Chart ---
        perf_df = pd.DataFrame(list(performance_data.items()), columns=['Algorithm', 'Time (ms)']).sort_values('Time (ms)')
        
        chart = alt.Chart(perf_df).mark_bar().encode(
            x=alt.X('Time (ms):Q', title='Time (milliseconds)'),
            y=alt.Y('Algorithm:N', sort='-x', title='Algorithm'),
            color=alt.condition(
                alt.datum.Algorithm == recommendation, # Highlight the recommended algorithm
                alt.value('orange'),
                alt.value('steelblue')
            ),
            tooltip=['Algorithm', 'Time (ms)']
        ).properties(
            title='Algorithm Execution Time on Your Data'
        )
        st.altair_chart(chart, use_container_width=True)

    # Clean up the temporary file
    os.remove(temp_path)
