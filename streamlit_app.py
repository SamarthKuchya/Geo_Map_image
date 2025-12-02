import os
from typing import Optional

import streamlit as st
from PIL import Image

from property_analyzer_v2 import analyze_property


def load_image(path: Optional[str]) -> Optional[Image.Image]:
    """Safely load an image if the path exists."""
    if not path or path == "N/A":
        return None
    if not os.path.exists(path):
        return None
    try:
        return Image.open(path)
    except Exception:
        return None


def main() -> None:
    st.set_page_config(
        page_title="Property Analysis System v2.0",
        layout="wide",
    )

    st.title("🏠 Property Analysis System v2.0")
    st.caption(
        "Analyze a property from an address or latitude,longitude and view the detected home and garden areas."
    )

    with st.form("property_form"):
        location = st.text_input(
            "Address or coordinates",
            value="23.257300,77.480669",
            help=(
                "You can enter a full postal address "
                "(e.g. '1600 Amphitheatre Parkway, Mountain View, CA') "
                "or coordinates in the form 'lat,lon'."
            ),
        )

        submitted = st.form_submit_button("Analyze Property")

    if not submitted:
        st.info("Enter an address or coordinates and click **Analyze Property** to begin.")
        return

    if not location.strip():
        st.warning("Please enter an address or coordinates.")
        return

    with st.spinner("Analyzing property... this may take a few seconds."):
        results = analyze_property(location.strip())

    if results is None:
        st.error("Analysis failed. Please check the location and try again.")
        return

    st.success("Analysis complete.")

    # Show numeric results
    st.subheader("📊 Measurements")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Home (Building)**")
        st.write(f"Length: {results.get('home_length', 'N/A')}")
        st.write(f"Width: {results.get('home_width', 'N/A')}")
        st.write(f"Area: {results.get('home_area', 'N/A')}")

    with col2:
        st.markdown("**Garden / Green Area**")
        st.write(f"Length: {results.get('garden_length', 'N/A')}")
        st.write(f"Width: {results.get('garden_width', 'N/A')}")
        st.write(f"Area: {results.get('garden_area', 'N/A')}")

    # Show raw JSON for debugging / export
    with st.expander("Raw results (JSON)"):
        st.json(results)

    # Show images if available
    full_img = load_image(results.get("image_used"))
    cropped_img = load_image(results.get("cropped_home_image"))

    if full_img or cropped_img:
        st.subheader("🖼️ Visualizations")
        img_col1, img_col2 = st.columns(2)

        if full_img:
            with img_col1:
                st.markdown("**Full View (Processed Image)**")
                st.image(full_img, use_column_width=True)

        if cropped_img:
            with img_col2:
                st.markdown("**Cropped Home View**")
                st.image(cropped_img, use_column_width=True)
    else:
        st.info("No visualization images were generated for this analysis.")


if __name__ == "__main__":
    main()


