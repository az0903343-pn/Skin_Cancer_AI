# 🔬 DermaVision AI — Skin Lesion Image Classifier

An advanced Streamlit interface for a student CNN image-classification project trained with the HAM10000 dataset.

## Files required

Keep these in the repository root:

- `app.py`
- `requirements.txt`
- `skin_cancer_model.keras`
- `class_names.json`

Optional:
- `Skin_Cancer_Detector.ipynb`
- `training_history.json`
- `test_predictions.csv`

## Run locally

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install:

```bash
pip install -r requirements.txt
```

Run:

```bash
streamlit run app.py
```

## Deployment

Deploy `app.py` using Streamlit Community Cloud after pushing the repository to GitHub.

If the trained `.keras` model is too large for a normal GitHub upload, use Git LFS or an appropriate model-storage service.

## Important

This is an educational demonstration, not a medical device or diagnostic system. The model is not clinically validated. Do not use its output to make medical or treatment decisions.
