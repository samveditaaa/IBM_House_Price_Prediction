# House Price Prediction Using Machine Learning

**AICTE | IBM SkillsBuild Data Analytics with AI Internship 2026 | BharatCares**

A Streamlit app that estimates a house price from seven property features using a pre-trained regression model.

## Live app setup

The repository includes the model artifact `house_price_model.pkl`; no notebook execution or model retraining is needed to deploy the predictor.

1. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
2. Select **Create app → Deploy a public app from GitHub**.
3. Repository: `samveditaaa/IBM_House_Price_Prediction`
4. Branch: `main`
5. Main file path: `app.py`
6. Click **Deploy**. The cloud service installs `requirements.txt` and runs the app.

If a model loading error appears, inspect **Manage app → Logs** for the underlying error. A model saved under one version of scikit-learn may need to be re-exported or run with a compatible version. Do not retrain the artifact without validating prediction changes.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Predictor inputs

- Square footage
- Bedrooms and bathrooms
- Year built
- Lot size
- Garage size
- Neighborhood quality

The output is an estimated house price in US dollars. Predictions are educational estimates, not property appraisals.

## Dataset and analysis

`house_price_regression_dataset.csv` contains `Square_Footage`, `Num_Bedrooms`, `Num_Bathrooms`, `Year_Built`, `Lot_Size`, `Garage_Size`, `Neighborhood_Quality`, and `House_Price`.

`analysis.py` explores the dataset and evaluates Linear, Ridge and Lasso Regression. To run the separate exploratory analysis locally, install its plotting dependencies (`matplotlib`, `seaborn`) as well. Running `analysis.py` writes over `house_price_model.pkl`, so keep a backup if you intend to compare it with the supplied trained model.

## Included files

- `app.py`: Streamlit interface
- `house_price_model.pkl`: pre-trained model
- `house_price_regression_dataset.csv`: training dataset
- `analysis.py`: exploration and model training
- `requirements.txt`: web app dependencies

**Author:** Samvedita Soumya
