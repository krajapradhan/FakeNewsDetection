import joblib
import pandas as pd
from preprocess import load_data, prepare_dataframe

def load_models(fd_path="models/fake_detector.joblib", sc_path="models/source_classifier.joblib"):
    fd = joblib.load(fd_path)
    sc_obj = joblib.load(sc_path)
    sc_pipeline = sc_obj['pipeline']
    le = sc_obj['label_encoder']
    return fd, sc_pipeline, le

def predict_single(text, fd, sc_pipeline, le):
    prob = fd.predict_proba([text])[0,1]
    label = "FAKE" if prob>0.5 else "REAL"
    src_pred = sc_pipeline.predict([text])[0]
    src_name = le.inverse_transform([src_pred])[0]
    return {"label": label, "prob_fake": float(prob), "pred_source": src_name}