import os

import streamlit as st

from property_analyzer_v2 import analyze_property


st.set_page_config(
    page_title="Property Analyzer",
    layout="wide",
)

st.title("🏠 Property Analyzer v2.0")
st.write(
    "Enter an address or latitude,longitude to analyze building and garden dimensions "
    "using satellite imagery."
)


with st.sidebar:
    st.header("Input")
    location_input = st.text_input(
        "Address or coordinates",
        value="23.257300,77.480669",
        help="You can paste an address like "
             "'Chhattisgarh Colony, Prakash Nagar, Bhopal, Madhya Pradesh 462022' "
             "or coordinates like '23.257300,77.480669'.",
    )
    run_button = st.button("Analyze property", type="primary")


def run_analysis(location: str):
    """Wrapper so we can cache purely on input string."""
    # analyze_property writes images to disk and returns a dict
    return analyze_property(location)


if run_button and location_input.strip():
    with st.spinner("Analyzing property, this may take 10–30 seconds..."):
        try:
            results = run_analysis(location_input.strip())
        except Exception as e:
            st.error(f"Analysis failed: {e}")
            st.stop()

    if not results:
        st.warning("No results returned for this location. Try a different address or coordinates.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Home / Building")
        st.metric("Length", results.get("home_length", "0 ft"))
        st.metric("Width", results.get("home_width", "0 ft"))
        st.metric("Area", results.get("home_area", "0 sq ft"))

    with col2:
        st.subheader("Garden / Green Area (overall bounding box)")
        st.metric("Length", results.get("garden_length", "0 ft"))
        st.metric("Width", results.get("garden_width", "0 ft"))
        st.metric("Area", results.get("garden_area", "0 sq ft"))

    st.subheader("Raw Results")
    st.json(results)

    st.subheader("Images")
    images_row = st.columns(2)

    processed_path = results.get("image_used")
    cropped_path = results.get("cropped_home_image")

    with images_row[0]:
        if processed_path and os.path.exists(processed_path):
            st.caption("Full processed view")
            st.image(processed_path, use_column_width=True)
        else:
            st.info("Full processed image not found.")

    with images_row[1]:
        if cropped_path and cropped_path != "N/A" and os.path.exists(cropped_path):
            st.caption("Cropped home view")
            st.image(cropped_path, use_column_width=True)
        else:
            st.info("Cropped home image not available.")


