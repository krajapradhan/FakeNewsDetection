# FakeNewsDataset - Fake News Detection & Source Identification

This is an end-to-end starter AIML project that:
- Detects whether a news article is FAKE or REAL (binary classification).
- Attempts to identify the source/domain where the article was generated (source classification).

What you get in this ZIP:
- `data/sample_news.csv` — a small synthetic sample to run the pipeline locally.
- `src/preprocess.py` — data loading & basic preprocessing.
- `src/train.py` — trains TF-IDF + Logistic Regression models for fake-detection and source classification.
- `src/evaluate.py` — evaluation helper to print metrics and confusion matrices.
- `src/app_streamlit.py` — simple Streamlit demo to try model predictions locally.
- `requirements.txt` — Python dependencies.
- `README.md` — this file.
- `.gitignore`, `LICENSE`.

Notes:
- This starter uses a classical ML baseline (TF-IDF + Logistic Regression) so it runs quickly on CPU.
- For a full project using FakeNewsNet (with social context), download FakeNewsNet separately and replace `data/sample_news.csv` with your hydrated dataset.
- To make a resume-ready project: run experiments, save model artifacts, add EDA notebooks and result screenshots, and push the repo to GitHub.

## Quick start (local)
1. Create a venv and install requirements:
   ```
   python -m venv venv
   source venv/bin/activate   # on Windows: venv\\Scripts\\activate
   pip install -r requirements.txt
   ```
2. Try training (this uses the small sample dataset):
   ```
   python src/train.py --data_path data/sample_news.csv --output_dir models
   ```
   This will train two models and save them under `models/`.

3. Run the local demo:
   ```
   streamlit run src/app_streamlit.py
   ```

## Using FakeNewsNet or your own dataset
- Replace `data/sample_news.csv` with your dataset containing columns: `title`, `text`, `label` (FAKE/REAL), `source` (domain or publisher). Adjust paths in scripts if needed.

If you want, I can also:
- Provide a full Jupyter notebook with EDA and hyperparameter tuning.
- Add a Transformer (BERT) fine-tuning notebook (requires GPU / Colab).
- Create a GitHub-ready README and a short presentation slide.