# Bahrain Real Estate | Rental Price Prediction

## Project Overview

This project was developed for the General Assembly Machine Learning Competition (Project 3), hosted on Kaggle. It focuses on predicting monthly rental prices in Bahrain's real estate market using property-related data and regression models.

The objective is to estimate rental prices in Bahraini dinars (BHD) while minimizing prediction errors, starting with a simple baseline model and improving it through exploratory data analysis, feature engineering, model experimentation, and hyperparameter tuning.

**Competition:** [Bahrain Real Estate | Rental Price Prediction Challenge](https://www.kaggle.com/competitions/bahrain-real-estate-rental-price-prediction-challenge)

## Dataset

The dataset contains rental property listings in Bahrain, including property type, location, number of bedrooms and bathrooms, property size, furnishing status, and listing information.

| Dataset | Rows | Columns |
| --- | ---: | ---: |
| Training dataset | 27,763 | 37 |
| Test dataset | 6,941 | 36 |
| Sample submission | 6,941 | 2 |

- **Target variable:** `rent` (monthly rental price in BHD).
- **Evaluation metric:** Mean Absolute Error (MAE). Lower values indicate better predictive performance.
- **Property identifier:** `Property_id` is retained for submission purposes, not used as a model feature.

## Project Workflow

| Notebook | Description |
| --- | --- |
| [01_Bahrain_Rental_Price_Prediction.ipynb](01_Bahrain_Rental_Price_Prediction.ipynb) | Initial data inspection, six baseline features, median imputation, one-hot encoding, Linear Regression, validation, and first Kaggle submission. |
| [02_EDA_and_Data_Preparation.ipynb](02_EDA_and_Data_Preparation.ipynb) | Exploratory data analysis, visualizations, data quality assessment, cleaning, feature selection, feature engineering, and preparation of the datasets. |
| [03_Model_Development_and_Experimentation.ipynb](03_Model_Development_and_Experimentation.ipynb) | Preprocessing pipelines and comparison of Linear Regression, K-Nearest Neighbors, and Decision Tree Regression using two feature sets. |
| [04_Hyperparameter_Tuning_and_Final_Model.ipynb](04_Hyperparameter_Tuning_and_Final_Model.ipynb) | Cross-validation, hyperparameter tuning, final model selection, retraining on the complete training dataset, and final Kaggle submission. |

## Exploratory Data Analysis

The EDA examined missing values, duplicate records, numerical and categorical feature distributions, potential outliers, and relationships between property characteristics and monthly rent.

Key observations:

- The median monthly rent is 450 BHD, compared with a mean of 583.99 BHD. The rental price distribution is highly right-skewed.
- Apartments are the most frequently listed property type, followed by villas.
- Property size, bathrooms, and bedrooms have positive correlations with monthly rent of approximately 0.63, 0.61, and 0.54, respectively.
- Median rental prices differ across property types and locations. Furnishing and utility inclusion were also considered as potential features.

## Data Cleaning and Feature Engineering

- Removed four entirely missing columns (`price_per_sqm`, `down_payment`, `completion_status`, and `floor_plans`) and the constant `offer` column.
- Checked duplicate records and property IDs. No rows required removal.
- Retained extreme values because they may represent valid property listings.
- Extracted `listing_year` and `listing_month` from the listing date.
- Compared six baseline features with an expanded set of twelve features.

| Feature set | Features |
| --- | --- |
| Baseline | `property_type`, `governorate`, `city`, `bedrooms`, `bathrooms`, `area_sqm` |
| Additional features | `area`, `location_full`, `include_w_e`, `furnished`, `listing_year`, `listing_month` |

The expanded feature set combines the baseline and additional features. The same 80/20 train-validation split (`random_state=42`) was used for model comparison. For the model experiments, preprocessing was performed within pipelines using median imputation and standard scaling for numerical features, and constant imputation and one-hot encoding for categorical features. The preprocessing steps were fitted on training data rather than on the validation or competition test data.

## Model Development and Evaluation

The following validation MAE scores were obtained before hyperparameter tuning:

| Model | Baseline features | Expanded features |
| --- | ---: | ---: |
| Linear Regression | 141.54 | 136.18 |
| K-Nearest Neighbors (KNN) | 124.53 | **120.53** |
| Decision Tree Regression | 125.65 | 133.90 |

The expanded features improved Linear Regression and KNN, but did not improve Decision Tree Regression. KNN with the expanded feature set achieved the lowest validation MAE before tuning.

## Hyperparameter Tuning

Three-fold cross-validation with negative mean absolute error scoring was used to tune the selected models.

| Model | Tuning method | Before tuning MAE | After tuning MAE |
| --- | --- | ---: | ---: |
| KNN (expanded features) | GridSearchCV | 120.53 | **119.10** |
| Decision Tree (baseline features) | RandomizedSearchCV | 125.65 | 125.73 |

The final model was KNN with 12 features, `n_neighbors=10` and `weights="distance"`. It was selected based on validation MAE and retrained on the complete labeled training dataset before predicting the competition test data.

## Kaggle Submission Results

| Model | Validation MAE (BHD) | Kaggle public MAE (BHD) |
| --- | ---: | ---: |
| Linear Regression (baseline, adjusted predictions) | 141.54 | 142.69 |
| Tuned KNN (final model) | **119.10** | **113.97** |

The baseline validation MAE was 141.58 BHD before applying a lower bound of zero to its predictions.

Compared with the adjusted baseline, the final model reduced validation MAE by approximately **15.85%** and Kaggle public MAE by approximately **20.13%**.

The validation and Kaggle public scores are calculated on different data, so they are reported separately. The public score is not a private leaderboard result.

## Tools and Libraries

Python, Jupyter Notebook, NumPy, Pandas, Matplotlib, Seaborn, and scikit-learn.

## How to Run

1. Obtain authorized access to the competition data on Kaggle and download `train.csv`, `test.csv`, and `sample_submission.csv`.
2. Place the three files in the same local folder as the notebooks.
3. Install the required Python packages, if needed:

   ```bash
   pip install notebook numpy pandas matplotlib seaborn "scikit-learn>=1.2"
   ```

4. Open Jupyter Notebook and run the notebooks in numerical order. Notebook 01 creates `submission.csv`. Notebook 02 generates `train_prepared.csv` and `test_prepared.csv`, which are required by notebooks 03 and 04.
5. Notebook 04 generates `submission_final.csv` with the two required columns: `Property_id` and `rent`.

The raw dataset, prepared datasets, and submission CSV files are not distributed in this repository. Obtain the data directly through the competition and follow its access rules. Individual listing and prediction previews, as well as plots displaying individual data points, are omitted from the public notebook outputs; the original code remains available to regenerate them locally. Aggregate results and visualizations are retained.

## Conclusion

The project demonstrates the complete progression from a simple Linear Regression baseline to an improved KNN regression model. Exploratory analysis, feature engineering, model comparison, and hyperparameter tuning helped reduce prediction error. The final model achieved a validation MAE of 119.10 BHD and a Kaggle public MAE of 113.97 BHD, improving on the initial submission.
