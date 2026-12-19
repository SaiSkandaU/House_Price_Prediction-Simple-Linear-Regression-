# House Price Prediction using Linear Regression

A beginner-friendly machine learning project that predicts house prices from area (square feet) using Simple Linear Regression in scikit-learn. The project generates a synthetic housing dataset, trains a model, evaluates it, and visualizes the regression line.

---

## Table of Contents

- [Overview](#overview)
- [Tech Stack](#tech-stack)
- [Dataset](#dataset)
- [Setup](#setup)
- [Workflow](#workflow)
- [Results](#results)
- [Project Structure](#project-structure)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Author](#author)

---

## Overview

This project demonstrates the end-to-end flow of a basic supervised learning problem:

1. Generate a synthetic dataset of house areas and prices
2. Split the data into training and test sets
3. Train a Linear Regression model
4. Predict prices and evaluate with Mean Squared Error
5. Visualize actual data against the fitted regression line

## Tech Stack

| Component     | Technology                 |
|---------------|----------------------------|
| Language      | Python 3                   |
| Data handling | Pandas, NumPy              |
| Modeling      | scikit-learn               |
| Visualization | Matplotlib                 |
| Environment   | Google Colab / Jupyter     |

## Dataset

The dataset is **synthetic** and generated inside the notebook (seed `42` for reproducibility), then saved as `House Price Prediction Dataset.csv`.

| Column | Description                  | Range / Generation              |
|--------|------------------------------|---------------------------------|
| Area   | House size in square feet    | Random integers between 800–3999 |
| Price  | House price                  | `Area × 150 + 50,000 + noise`   |

- **Samples:** 100
- **Noise:** Gaussian, mean 0, standard deviation 30,000
- **Train/test split:** 80% / 20% (`random_state=42`)

## Setup

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
jupyter notebook House_Price_Prediction.ipynb
```

On Google Colab, all required libraries are preinstalled. Open the notebook and run all cells in order.

## Workflow

### 1. Generate and save data

```python
np.random.seed(42)
area = np.random.randint(800, 4000, 100)
price = area * 150 + np.random.normal(0, 30000, 100) + 50000

df_synthetic = pd.DataFrame({'Area': area, 'Price': price})
df_synthetic.to_csv(csv_filename, index=False)
```

### 2. Load data and split

```python
data = pd.read_csv(csv_filename)
X = data[['Area']]
y = data['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 3. Train the model

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

### 4. Predict and evaluate

```python
y_pred = model.predict(X_test)

new_house = pd.DataFrame({'Area': [1500]})
print("Predicted price for 1500 sqft:", model.predict(new_house)[0])
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
```

### 5. Visualize

A scatter plot of actual test data with the fitted regression line overlaid.

## Results

| Metric                         | Value              |
|--------------------------------|--------------------|
| Learned slope (price per sqft) | ≈ 153.28           |
| Learned intercept              | ≈ 42,185           |
| Predicted price for 1,500 sqft | ≈ 272,108          |
| Mean Squared Error (MSE)       | ≈ 1,177,477,286    |
| Root Mean Squared Error (RMSE) | ≈ 34,314           |
| R² score                       | ≈ 0.949            |

**Interpretation**

- The model recovers a slope close to the true value of 150 used to generate the data, which confirms it learned the underlying relationship.
- RMSE (~34,314) is in the same units as price, so predictions are off by roughly 34K on average, consistent with the 30K noise injected into the data.
- An R² of about 0.95 means area explains roughly 95% of the variance in price on the test set.

> RMSE and R² are not printed in the notebook. Add `np.sqrt(mse)` and `r2_score` to display them.

## Project Structure

```
house-price-prediction/
├── House_Price_Prediction.ipynb       # Main notebook
├── House Price Prediction Dataset.csv # Generated when the notebook runs
└── README.md
```

## Limitations

- The data is synthetic, so the near-perfect linear relationship will not hold on real housing data.
- Only one feature (Area) is used. Real prices also depend on location,
