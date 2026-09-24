# House Price Prediction Using Machine Learning

**AICTE | IBM SkillsBuild Data Analytics with AI Internship 2026 | BharatCares**

## Overview
An end-to-end machine-learning regression project for estimating house prices from property characteristics.

## Features
- Data inspection and missing-value analysis
- Descriptive statistics
- House-price distribution
- Square-footage vs price analysis
- Bedrooms vs price box plot
- Correlation heatmap
- Linear, Ridge and Lasso Regression
- MAE, RMSE and R² evaluation
- Joblib model saving
- Streamlit prediction interface

## Dataset
`house_price_regression_dataset.csv`

Columns:
`Square_Footage`, `Num_Bedrooms`, `Num_Bathrooms`, `Year_Built`, `Lot_Size`, `Garage_Size`, `Neighborhood_Quality`, `House_Price`

## Run
```bash
pip install -r requirements.txt
jupyter notebook
```
Run the notebook to create `house_price_model.pkl`, then:

```bash
streamlit run app.py
```

The app normally opens at `http://localhost:8501`.

## Project Structure
```text
house_price_regression_dataset.csv
Samvedita_House_Price_Prediction.ipynb
app.py
house_price_model.pkl
requirements.txt
README.md
```

## Observed Test Run
The development run used an 80/20 train-test split and produced approximately:
- Linear Regression: MAE 8174.58, RMSE 10071.48, R² 0.998426
- Ridge Regression: MAE 8241.59, RMSE 10123.29, R² 0.998410
- Lasso Regression: MAE 8174.61, RMSE 10071.50, R² 0.998426

During Streamlit testing, a sample prediction displayed `$465,322.87`. The result changes with the input values.
