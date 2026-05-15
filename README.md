# Machine Learning Pipeline on Real Estate OBT

This project focuses on building a Machine Learning pipeline using the **ML schema** created in the Data Warehouse phase of the real estate data project.

The objective is to extract the **One Big Table (OBT)** from PostgreSQL, apply post-database ML transformations, train regression and classification models, evaluate their performance, and export the trained models.

## Project Context

After the real estate data was scraped, cleaned, and loaded into the Data Warehouse, two schemas were created:

- `bi_schema`: used for Business Intelligence and Power BI dashboards
- `ml_schema`: used for Machine Learning

This project uses only:

```text
ml_schema.obt_annonces
```

The OBT table contains all real estate features in one flat table, making it suitable for ML preparation and model training.

## Pipeline Logic

The ML workflow follows this order:

```text
OBT Extraction -> Train/Test Split -> Feature Engineering -> Encoding/Scaling -> Training -> Evaluation -> Model Export
```

Important: all ML transformations are applied **after extracting the data from the database**, not before.

## Project Structure

```text
Machine Learning Pipeline on OBT/
  .env
  .gitignore
  requirements.txt
  README.md
  ML/
    machine_learning.ipynb
    ml_pipeline.py
    model_building.py
    reports.py
    models/
      ridge_regression_price_model.pkl
      logistic_regression_market_segment_model.pkl
```

## Files Description

### `ML/machine_learning.ipynb`

Notebook used for experimentation and step-by-step learning.

It contains:

- extraction from `ml_schema.obt_annonces`
- data understanding
- train/test split
- preprocessing
- regression modeling
- classification modeling
- evaluation
- error analysis
- feature importance
- model export

### `ML/ml_pipeline.py`

Automated ML pipeline script.

It runs the full workflow automatically:

- connects to PostgreSQL
- extracts the OBT table
- trains the regression model
- trains the classification model
- evaluates both models
- exports trained models

### `ML/model_building.py`

Contains reusable model-building functions:

- preprocessing pipeline
- Ridge Regression pipeline
- Logistic Regression pipeline

### `ML/reports.py`

Contains reusable evaluation functions:

- regression metrics
- classification metrics
- classification report

### `ML/models/`

Contains exported trained models in `.pkl` format.

These files are binary model files and are loaded using `joblib`.

## Data Source

The data is extracted from PostgreSQL:

```sql
SELECT * FROM ml_schema.obt_annonces;
```

The table contains 331 rows and 14 columns.

Main columns include:

- `price`
- `surface`
- `rooms`
- `baths`
- `city`
- `quartier`
- `price_per_m2`
- `condition_estimate`
- `market_segment`
- `property_size_category`

## Preprocessing

The preprocessing is handled with scikit-learn pipelines.

### Numerical Features

Numerical columns are processed using:

- median imputation for missing values
- standard scaling

### Categorical Features

Categorical columns are processed using:

- most frequent value imputation
- one-hot encoding

This makes the workflow reproducible and avoids data leakage.

## Regression Model

### Objective

Predict the real estate listing price.

```text
Target variable: price
```

### Models Tested

- Linear Regression
- Random Forest Regressor
- Ridge Regression

### Best Model

The best regression model was:

```text
Ridge Regression
```

### Regression Results

```text
MAE: 262,553.16
MSE: 134,011,612,777.72
R2: 0.5363
```

### Interpretation

The Ridge Regression model explains around **53.6%** of the variation in property prices.

The average prediction error is around **262K MAD**.

This result is acceptable for a first regression model, especially considering the limited dataset size.

## Classification Model

### Objective

Predict the real estate market segment.

```text
Target variable: market_segment
```

Classes:

```text
Moyen Standing
Haut Standing
Economique
```

### Models Tested

- Logistic Regression
- Random Forest Classifier

### Best Model

The best classification model was:

```text
Logistic Regression
```

### Classification Results

```text
Accuracy: 0.8657
Precision: 0.8791
Recall: 0.8657
F1-score: 0.8567
```

### Classification Report

```text
                precision    recall  f1-score   support

 Haut Standing       0.85      0.89      0.87        19
Moyen Standing       0.85      0.97      0.91        35
    Economique       1.00      0.54      0.70        13

      accuracy                           0.87        67
     macro avg       0.90      0.80      0.83        67
  weighted avg       0.88      0.87      0.86        67
```

### Interpretation

The Logistic Regression model achieved an accuracy of around **86.6%**.

It performs well for `Moyen Standing` and `Haut Standing`.

The `Economique` class has lower recall, meaning some economical listings are misclassified. This may be due to the smaller number of examples in that class.

## SMOTE Decision

SMOTE was not applied.

Reason:

- the dataset is relatively small
- synthetic samples could make the model overfit
- class imbalance is present but not extreme

Instead, the classification split uses stratification to preserve class distribution.

## Model Export

The best models are exported using `joblib`.

Exported files:

```text
ML/models/ridge_regression_price_model.pkl
ML/models/logistic_regression_market_segment_model.pkl
```

Each exported file includes:

- preprocessing steps
- encoding/scaling
- trained model

This makes the models reusable for future predictions.

## How to Run the Pipeline

Make sure PostgreSQL is running and the database contains:

```text
ml_schema.obt_annonces
```

Then run:

```powershell
cd "C:\Users\user\Desktop\Machine Learning Pipeline on OBT"
.\.venv\Scripts\python.exe ML\ml_pipeline.py
```

Expected output:

```text
Starting ML pipeline...
OBT extracted successfully: 331 rows, 14 columns

Ridge Regression Results
...

Logistic Regression Results
...

Models exported successfully
```

## Requirements

Main libraries used:

- pandas
- numpy
- scikit-learn
- SQLAlchemy
- psycopg2-binary
- python-dotenv
- joblib

Install requirements with:

```powershell
pip install -r requirements.txt
```

## Limitations

- The dataset is small, with around 331 rows.
- No temporal column is available, so time-based features could not be created.
- The classification target `market_segment` depends on existing business segmentation logic.
- Some features, such as `price_per_m2`, were removed from model inputs when necessary to avoid data leakage.

## Future Improvements

Possible improvements include:

- collect more listings
- add listing publication date or scraping date
- test additional models
- tune hyperparameters
- improve geographic features
- deploy the trained models through an API or dashboard

## Conclusion

This project implements a complete beginner-friendly Machine Learning workflow using the Data Warehouse OBT table.

It covers extraction, preprocessing, regression, classification, model evaluation, model interpretation, automation, and export of trained models.
