# 🌾 Crop Yield Prediction

Predict expected crop production (`hg/ha_yield`) using weather and soil-related
features (rainfall, pesticide usage, temperature) and location/crop information.

## 📊 Models
- Random Forest Regressor
- XGBoost Regressor
- LightGBM Regressor

Evaluated with **RMSE**, **MAE**, and **R² Score**.

## 📁 Project Structure
```
crop-yield-prediction/
├── data/
│   └── yield_df.csv              # dataset
├── notebooks/
│   └── crop_yield_prediction.ipynb   # full EDA + training notebook (Colab-ready)
├── models/
│   └── crop_yield_model.pkl      # trained pipeline (best model)
├── app.py                        # Streamlit frontend
├── main.py                       # FastAPI backend
├── requirements.txt
└── README.md
```

## 🚀 Run the Notebook (Google Colab)
1. Open `notebooks/crop_yield_prediction.ipynb` in Google Colab.
2. Upload `data/yield_df.csv` when prompted (or mount Google Drive).
3. `Runtime → Run all`.

## 🖥️ Run Locally

```bash
git clone https://github.com/<your-username>/crop-yield-prediction.git
cd crop-yield-prediction
pip install -r requirements.txt
```

**FastAPI backend:**
```bash
uvicorn main:app --reload
# Visit http://127.0.0.1:8000/docs to test the /predict endpoint
```

**Streamlit frontend:**
```bash
streamlit run app.py
```

## ☁️ Deploy on Streamlit Community Cloud
1. Push this repo to GitHub (see below).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → select this repo → branch `main` → main file path `app.py`.
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` automatically.

> Note: `models/crop_yield_model.pkl` (~50 MB) is included directly in the repo so the
> app works out of the box on Streamlit Cloud — no need to retrain on deploy.

## 📤 Push This Repo to GitHub

```bash
cd crop-yield-prediction
git init
git add .
git commit -m "Initial commit: crop yield prediction project"
git branch -M main
git remote add origin https://github.com/<your-username>/crop-yield-prediction.git
git push -u origin main
```

## 🔧 Feature Engineering
- `years_since_start` — normalized year trend
- `rain_temp_interaction` — rainfall × temperature interaction
- `pesticide_per_mm_rain` — pesticide intensity relative to rainfall

## 📈 Results (example run)
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Random Forest | ~9,700 | ~3,700 | ~0.987 |
| XGBoost | ~15,300 | ~9,900 | ~0.968 |
| LightGBM | ~17,200 | ~10,300 | ~0.959 |

*(Exact numbers vary slightly by random seed / hyperparameters — see the notebook.)*
