import os
import io
from typing import List, Dict, Any, Optional, Tuple

import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd

from atc.processing import extract_traits_from_image
from atc.scoring import score_traits
from atc.storage import ResultsStore


APP_TITLE = "AI-based Auto Recording of Animal Type Classification (ATC)"


def ensure_dirs() -> str:
    outputs_dir = os.path.join("data")
    os.makedirs(outputs_dir, exist_ok=True)
    return outputs_dir


def image_to_array(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"))


def process_single_image(
    image: Image.Image,
    reference_height_cm: Optional[float],
    mode: str,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    np_img = image_to_array(image)
    traits, debug = extract_traits_from_image(
        np_img,
        reference_height_cm=reference_height_cm,
        mode=mode,
    )
    return traits, debug


def render_results_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    if not results:
        return pd.DataFrame()
    df = pd.DataFrame(results)
    # Order columns
    preferred = [
        "file_name",
        "mode",
        "scale_cm_per_px",
        "body_length_cm",
        "height_at_withers_cm",
        "chest_width_cm",
        "rump_angle_deg",
        "score_body_length",
        "score_height_withers",
        "score_chest_width",
        "score_rump_angle",
        "composite_score",
    ]
    cols = [c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]
    df = df[cols]
    return df


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    outputs_dir = ensure_dirs()
    store = ResultsStore(base_dir=outputs_dir)

    st.title(APP_TITLE)
    st.caption("Rashtriya Gokul Mission • Progeny Testing & Pedigree Selection support tool")

    with st.sidebar:
        st.header("Settings")
        mode = st.selectbox(
            "Processing Mode",
            options=["Automatic (AI)", "Manual Assist"],
            help="Automatic uses AI + CV. Manual Assist guides landmark detection with CV fallbacks.",
        )
        reference_height_cm = st.number_input(
            "Reference height (cm) [optional]",
            min_value=0.0,
            value=0.0,
            help=(
                "If known, enter an approximate real-world height (e.g., height at withers) to scale pixels to cm. "
                "Otherwise, scores will be normalized to the image size."
            ),
        )
        auto_save = st.checkbox("Auto-record results to CSV/JSON", value=True)

    tabs = st.tabs(["Single Image", "Batch Processing", "Records"])

    # Single Image Tab
    with tabs[0]:
        st.subheader("Single Image Evaluation")
        file = st.file_uploader("Upload image of cattle/buffalo", type=["jpg", "jpeg", "png"]) 
        if file is not None:
            image = Image.open(file)
            st.image(image, caption="Uploaded image", use_container_width=True)
            if st.button("Process Image", type="primary"):
                traits, debug = process_single_image(
                    image=image,
                    reference_height_cm=(reference_height_cm or None),
                    mode="auto" if mode.startswith("Automatic") else "manual",
                )
                scores = score_traits(traits)

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("### Measurements")
                    st.json(traits)
                with col2:
                    st.markdown("### Scores")
                    st.json(scores)

                if debug.get("viz") is not None:
                    st.markdown("### Analysis Visualization")
                    st.image(debug["viz"], caption="Detected contour and landmarks", use_column_width=True)

                record = {
                    "file_name": getattr(file, "name", "image"),
                    "mode": mode,
                    **traits,
                    **scores,
                }
                if auto_save:
                    store.append_record(record)
                    st.success("Saved to records")

    # Batch Tab
    with tabs[1]:
        st.subheader("Batch Evaluation")
        batch_files = st.file_uploader(
            "Upload multiple images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if batch_files:
            if st.button("Run Batch", type="primary"):
                results: List[Dict[str, Any]] = []
                for f in batch_files:
                    image = Image.open(f)
                    traits, _ = process_single_image(
                        image=image,
                        reference_height_cm=(reference_height_cm or None),
                        mode="auto" if mode.startswith("Automatic") else "manual",
                    )
                    scores = score_traits(traits)
                    record = {
                        "file_name": getattr(f, "name", "image"),
                        "mode": mode,
                        **traits,
                        **scores,
                    }
                    results.append(record)
                    if auto_save:
                        store.append_record(record)

                df = render_results_table(results)
                st.dataframe(df, use_container_width=True)
                st.success(f"Processed {len(results)} image(s)")

    # Records Tab
    with tabs[2]:
        st.subheader("Saved Records")
        df = store.read_all()
        st.dataframe(df, use_container_width=True)
        colA, colB = st.columns(2)
        with colA:
            if st.button("Download CSV"):
                csv = store.to_csv_bytes(df)
                st.download_button(
                    label="Download results.csv",
                    data=csv,
                    file_name="atc_results.csv",
                    mime="text/csv",
                )
        with colB:
            if st.button("Clear Records"):
                store.clear()
                st.warning("Records cleared")


if __name__ == "__main__":
    main()


