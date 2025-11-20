"""
Train two baseline models:
1) Fake news detector (binary)
2) Source/domain classifier (multi-class)

Saves models as joblib files under output_dir.
"""
import os
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from preprocess import load_data, prepare_dataframe

def train_fake_detector(X_train, y_train):
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1,2), min_df=1)),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear'))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline

def train_source_classifier(X_train, y_train):
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1,2), min_df=1)),
        ('clf', LogisticRegression(max_iter=1000, solver='lbfgs', multi_class='auto'))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline

def main(args):
    df = load_data(args.data_path)
    df = prepare_dataframe(df)
    # drop missing labels for fake detection
    df_fd = df.dropna(subset=['label_bin']).copy()
    X = df_fd['content']
    y = df_fd['label_bin'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)
    print("Training fake-news detector on {} samples".format(len(X_train)))
    fd_pipeline = train_fake_detector(X_train, y_train)
    preds = fd_pipeline.predict(X_test)
    print("Fake detector evaluation:")
    print(classification_report(y_test, preds, digits=4))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))
    os.makedirs(args.output_dir, exist_ok=True)
    joblib.dump(fd_pipeline, os.path.join(args.output_dir, "fake_detector.joblib"))
    print("Saved fake detector to", os.path.join(args.output_dir, "fake_detector.joblib"))

    # Source classifier
    df_sc = df.copy()
    le = LabelEncoder()
    df_sc['domain_label'] = le.fit_transform(df_sc['domain'].astype(str))
    Xs = df_sc['content']
    ys = df_sc['domain_label']
    X_train, X_test, y_train, y_test = train_test_split(Xs, ys, stratify=ys, test_size=0.2, random_state=42)
    print("Training source classifier on {} samples across {} classes".format(len(X_train), len(le.classes_)))
    sc_pipeline = train_source_classifier(X_train, y_train)
    preds = sc_pipeline.predict(X_test)
    print("Source classifier evaluation:")
    print(classification_report(y_test, preds, digits=4, target_names=le.classes_))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))
    joblib.dump({'pipeline': sc_pipeline, 'label_encoder': le}, os.path.join(args.output_dir, "source_classifier.joblib"))
    print("Saved source classifier to", os.path.join(args.output_dir, "source_classifier.joblib"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="data/sample_news.csv")
    parser.add_argument("--output_dir", type=str, default="models")
    args = parser.parse_args()
    main(args)