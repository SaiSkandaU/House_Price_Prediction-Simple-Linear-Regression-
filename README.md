# House Price Prediction using Linear Regression

How much should a house cost? One of the most obvious clues is its size, so I built a small machine learning model to see how well square footage alone can predict a price. This project uses Simple Linear Regression in scikit-learn, trained on a synthetic housing dataset, and ends with a chart showing how closely the model's line follows the data.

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

I made this project to get hands-on with the basics of supervised learning and to see the whole process from start to finish in one place. Here's what happens in the notebook:

1. I create a small made-up dataset of house sizes and prices, so there's nothing to download.
2. I hold back 20% of the data to test the model on houses it has never seen.
3. I train a Linear Regression model on the remaining 80%.
4. I ask it to predict prices, including one for a 1,500 sqft home, and measure how far off it is.
5. I plot the predictions against the real data to see how well the line fits.

It's a simple setup, but it covers the same steps you'd follow on a bigger, messier real-world problem.

## Tech Stack

| Component     | Technology             |
|---------------|------------------------|
| Language      | Python 3               |
| Data handling | Pandas, NumPy          |
| Modeling      | scikit-learn           |
| Visualization | Matplotlib             |
| Environment   | Google Colab / Jupyter |

## Dataset

The dataset is synthetic. It is generated inside the notebook with a fixed random seed (42) so results are reproducible, then saved as a CSV file named "House Price Prediction Dataset".

| Column | Description               | How it is generated                    |
|--------|---------------------------|----------------------------------------|
| Area   | House size in square feet | Random whole numbers from 800 to 3999  |
| Price  | House price               | Area × 150 + 50,000 + random noise     |

- **Samples:** 100 houses
- **Noise:** Gaussian, mean 0, standard deviation 30,000
- **Train/test split:** 80% training, 20% testing

## Setup

You need Python 3 along with Pandas, NumPy, Matplotlib, scikit-learn and Jupyter. Install them with pip, then open the notebook in Jupyter and run the cells from top to bottom.

If you use Google Colab, all of these libraries are already installed. Just upload or open the notebook and choose Run all.

## Workflow

1. **Generate the data.** Random house areas are created, and prices are calculated from them with some noise added so the data looks realistic. The result is saved to a CSV file.
2. **Load and split.** The CSV is read back in. Area is used as the input feature and Price as the target. The data is split 80/20 into training and test sets.
3. **Train the model.** A Linear Regression model learns the relationship between area and price from the training set.
4. **Predict and evaluate.** The model predicts prices for the test set and for a new 1,500 sqft house. Accuracy is measured with Mean Squared Error.
5. **Visualize.** A scatter plot shows the actual test data, with the fitted regression line drawn over it.

## Results

| Metric                         | Value           |
|--------------------------------|-----------------|
| Learned slope (price per sqft) | about 153.28    |
| Learned intercept              | about 42,185    |
| Predicted price for 1,500 sqft | about 272,108   |
| Mean Squared Error (MSE)       | about 1,177,477,286 |
| Root Mean Squared Error (RMSE) | about 34,314    |
| R² score                       | about 0.949     |

**What this means**

- The model learned a slope very close to the true value of 150 that was used to create the data, so it picked up the real pattern.
- The RMSE of roughly 34,000 is in the same units as price, and it lines up with the 30,000 of random noise added to the data.
- An R² of about 0.95 means house area explains around 95% of the variation in price on the test set.

Note: the notebook prints the predicted price and the MSE. The slope, intercept, RMSE and R² were calculated separately from the same code and seed, and you can add them to the notebook if you want them displayed.

## Project Structure

- `House_Price_Prediction.ipynb`: the main notebook
- `House Price Prediction Dataset.csv`: created automatically when the notebook runs
- `README.md`: this file

## Limitations

- The data is synthetic, so the almost perfectly straight relationship will not hold on real housing data.
- Only one feature (Area) is used. Real prices also depend on location, number of bedrooms, age of the property and more.
- MSE is in squared price units, which makes it hard to interpret on its own. RMSE is easier to read.

## Future Enhancements

- Use a real dataset, such as a Kaggle housing dataset or California Housing
- Add features like bedrooms, bathrooms and location
- Report RMSE, MAE and R² alongside MSE
- Compare other models such as Ridge, Lasso, Random Forest and Gradient Boosting
- Use cross-validation instead of a single train/test split
- Turn it into a small web app with Streamlit or Flask

## Author

**[Your Name]**
GitHub: [your-github-url] | LinkedIn: [your-linkedin-url]
