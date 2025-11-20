import pandas as pd
import os
from urllib.parse import urlparse

def load_data(path):
    df = pd.read_csv(path)
    return df

def basic_clean(text):
    if pd.isna(text):
        return ""
    t = str(text)
    # simple cleaning
    t = t.replace("\n", " ").strip()
    return t

def extract_domain(source_or_url):
    # If source looks like a domain, return it; if it's a url, parse domain.
    try:
        if "http" in str(source_or_url) or "." in str(source_or_url):
            parsed = urlparse(str(source_or_url))
            domain = parsed.netloc or parsed.path
            # strip www
            if domain.startswith("www."):
                domain = domain[4:]
            return domain.lower()
    except:
        pass
    return str(source_or_url).lower()

def prepare_dataframe(df):
    # Ensure columns
    df = df.copy()
    if 'title' in df.columns:
        df['title'] = df['title'].apply(basic_clean)
    else:
        df['title'] = ""
    if 'text' in df.columns:
        df['text'] = df['text'].apply(basic_clean)
    else:
        df['text'] = ""
    # combined content
    df['content'] = (df['title'].fillna('') + '. ' + df['text'].fillna('')).str[:20000]
    # label mapping - convert to binary: FAKE=1, REAL=0
    if 'label' in df.columns:
        df['label_bin'] = df['label'].str.upper().map({'FAKE':1,'REAL':0})
    else:
        df['label_bin'] = 0
    # source/domain
    if 'source' in df.columns:
        df['domain'] = df['source'].apply(extract_domain)
    elif 'url' in df.columns:
        df['domain'] = df['url'].apply(extract_domain)
    else:
        df['domain'] = 'unknown'
    return df