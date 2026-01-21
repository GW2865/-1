# GI Tuning Platform (Streamlit)

A web app for scenario-based parameter tuning and GI prediction.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```

## Deploy (Option A): Streamlit Community Cloud
1. Push this repo to GitHub.
2. Go to Streamlit Community Cloud and create a new app.
3. Select your repo and set **Main file path** to:
   - `app_streamlit.py`
4. Deploy, then share the generated URL.

## Deploy (Option B): Hugging Face Spaces (Streamlit)
1. Create a new Space and choose **Streamlit**.
2. Push this repo to the Space.
3. Wait for build, then share the Space URL.

## Notes
- We pin `urllib3<2` and `requests<2.32` to avoid OpenSSL/urllib3 v2 compatibility issues on some environments.
- Keep your dataset and scenarios as **user uploads** in the app (recommended). If you want default files, put them under `data/`.
