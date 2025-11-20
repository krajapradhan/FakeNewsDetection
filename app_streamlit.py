import streamlit as st
import joblib
from preprocess import basic_clean

st.set_page_config(layout="centered")
st.title("Fake News Detector & Source Identifier")

st.markdown("Enter article title and body to get predictions from the baseline models.")

title = st.text_input("Title")
body = st.text_area("Body", height=200)
if st.button("Predict"):
    content = (title or "") + ". " + (body or "")
    try:
        fd = joblib.load("models/fake_detector.joblib")
        sc_obj = joblib.load("models/source_classifier.joblib")
        sc_pipeline = sc_obj['pipeline']
        le = sc_obj['label_encoder']
        prob = fd.predict_proba([content])[0,1]
        label = "FAKE" if prob>0.5 else "REAL"
        src_idx = sc_pipeline.predict([content])[0]
        src_name = le.inverse_transform([src_idx])[0]
        st.write(f"**Prediction:** {label} (prob of FAKE = {prob:.3f})")
        st.write(f"**Predicted source/domain:** {src_name}")
    except Exception as e:
        st.error("Model files not found. Run training: python src/train.py --data_path data/sample_news.csv --output_dir models")
        st.write(str(e))