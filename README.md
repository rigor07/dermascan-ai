# DermaScan AI

A Streamlit app that classifies a photo of a skin lesion and explains the result in plain language.

It uses two models:

1. **Computer vision**: a Hugging Face image classifier ([`Anwarkh1/Skin_Cancer-Image_Classification`](https://huggingface.co/Anwarkh1/Skin_Cancer-Image_Classification)), trained on the HAM10000 dataset's 7 lesion types, predicts the condition and a confidence score.
2. **Gemini**: turns that prediction into a short, calm explanation with suggested next steps. Gemini only receives the predicted label and confidence, never the photo.

> **Disclaimer:** For educational purposes only. This is not a medical device and does not give a medical diagnosis. See a doctor about any skin concern.

## Run it locally

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then add your key
streamlit run app.py
```

Get a Gemini API key at [aistudio.google.com](https://aistudio.google.com/). You can also set `GEMINI_API_KEY` as an environment variable instead of using the secrets file. Without a key the app still classifies images; it just skips the written explanation.

The first run downloads the classifier model (about 340 MB) from Hugging Face, so it takes a little longer.

## Running it as a public demo

The key stays on the server: visitors never see it or need their own. Because every visitor uses your key, the app has guardrails:

- **5 analyses per visit**, and **200 new Gemini calls per day** across all visitors (`SESSION_LIMIT` and `DAILY_LIMIT` in `app.py`).
- **Cached explanations.** The explanation depends only on the label and the confidence (rounded to 5%), so repeat results reuse an earlier answer and cost nothing.
- **Graceful fallback.** If the key is missing, the daily limit is hit or Gemini returns an error, visitors still get the classification and confidence, with a note that the explanation is unavailable.

To deploy on [Streamlit Community Cloud](https://share.streamlit.io): create an app from this repo with `app.py` as the entry point, and paste the contents of `.streamlit/secrets.toml.example` (with your real key) into **Advanced settings → Secrets**.

Tip: use a key from a Google Cloud project **without billing enabled**. It stays on the free tier, so it can't run up charges; it can only hit the free rate limit, which the app handles.
