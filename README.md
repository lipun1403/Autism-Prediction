# Autism Spectrum Disorder (ASD) Predictor

A machine learning classification project that predicts Autism Spectrum Disorder (ASD) traits from behavioral screening scores (`A1_Score`–`A10_Score`), demographic details, and medical history. The workflow covers exploratory data analysis (EDA), data preprocessing, class-imbalance handling with SMOTE, hyperparameter tuning across three tree-based classifiers, artifact serialization, and a standalone inference notebook for scoring new inputs.

---

## Key Highlights & Insights

* **Class Imbalance:** The raw target (`Class/ASD`) contains **639** negative (`0`) and **161** positive (`1`) samples—roughly a 4:1 imbalance—addressed using **SMOTE** oversampling during training.
* **Correlations:** Screening scores show the strongest positive correlation with `Class/ASD`, led by `A6_Score` (`0.54`), `A4_Score` (`0.50`), `A3_Score` (`0.46`), `A9_Score` (`0.46`), `A5_Score` (`0.46`), and `A7_Score` (`0.45`).
* **Outliers:** IQR checks identified **39** outliers in `age` (right-skewed, range `2`–`89`) and **1** outlier in `result` (left-skewed, range `-6.14` to `15.85`).
* **Best Model:** Tuned **Random Forest** achieved the highest tuning accuracy (`0.93`) and was saved as `best_model.pkl`.

---

## Project Structure

```text
autism-predictor/
├── assets/                   # EDA plots & evaluation screenshots
├── train.csv                 # Raw training dataset (800 rows, 22 columns)
├── autism_prediction.ipynb   # EDA, preprocessing, SMOTE, tuning & model saving
├── predict.ipynb             # Loads saved .pkl artifacts & runs predictions
├── best_model.pkl            # Saved best classifier (RandomForestClassifier)
├── encoders.pkl              # Saved LabelEncoders dictionary
├── feature_columns.pkl       # Saved ordered list of feature column names
├── .gitignore
└── README.md
```

---

## Dataset Overview

* **File:** `train.csv` — **800 rows × 22 columns** (20 columns retained after dropping `ID` and `age_desc`).
* **Target Variable:** `Class/ASD`
  * `0` (No ASD traits): **639** samples
  * `1` (ASD traits): **161** samples
* **Input Features (19 used for modeling):**
  * **Screening Scores (binary `0`/`1`):** `A1_Score` through `A10_Score`
  * **Numerical:** `age` (cast to `int`, mean `27.96`, range `2`–`89`), `result` (float, mean `8.54`, range `-6.14` to `15.85`)
  * **Categorical:** `gender`, `ethnicity`, `jaundice`, `austim`, `contry_of_res`, `used_app_before`, `relation`

*(Note: Raw column spellings `austim` and `contry_of_res` are preserved in both training and inference.)*

---

## Exploratory Data Analysis (EDA)

### Target Class Distribution (`Class/ASD`)
![Class Distribution](assets/class_distribution.png)

### Numerical Feature Distributions
| Age Distribution | Result Distribution |
| :---: | :---: |
| ![Age Histplot](assets/age_distribution.png) | ![Result Histplot](assets/result_distribution.png) |

### Outlier Detection (Boxplots)
| Age Boxplot | Result Boxplot |
| :---: | :---: |
| ![Age Boxplot](assets/age_boxplot.png) | ![Result Boxplot](assets/result_boxplot.png) |

### Correlation Heatmap
![Correlation Heatmap](assets/correlation_heatmap.png)

---

## Data Preprocessing

1. **Type casting:** Converted `age` from float to `int`.
2. **Column removal:** Dropped `ID` and constant column `age_desc`.
3. **Country normalization:** Standardized values in `contry_of_res`:
   * `"Viet Nam"` → `"Vietnam"`
   * `"Hong Kong"` → `"China"`
   * `"AmericanSamoa"` → `"United States"`
4. **Encoding:** Label-encoded categorical features with `LabelEncoder` and saved the encoder mapping to `encoders.pkl`.
5. **Resampling:** Applied `SMOTE` (`imbalanced-learn`) to handle the `639 : 161` target imbalance.

---

## Model Tuning & Evaluation

### Hyperparameter Tuning (`RandomizedSearchCV`)

| Model | Best Accuracy |
| :--- | :---: |
| Decision Tree | `0.87` |
| **Random Forest** | **`0.93`** |
| XGBoost | `0.91` |

* **Selected Model:**
  ```python
  RandomForestClassifier(bootstrap=False, max_depth=20, n_estimators=50, random_state=42)
  ```

![Tuning Results](assets/tuning_results.png)

### Test Set Evaluation (160 samples)

* **Accuracy:** `0.82`
* **Confusion Matrix:**
  ```text
  [[108  16]
   [ 13  23]]
  ```
* **Classification Report:**

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `0` (No ASD traits) | `0.89` | `0.87` | `0.88` | `124` |
| `1` (ASD traits) | `0.59` | `0.64` | `0.61` | `36` |
| **Macro Avg** | `0.74` | `0.75` | `0.75` | `160` |
| **Weighted Avg** | `0.82` | `0.82` | `0.82` | `160` |

![Classification Report & Confusion Matrix](assets/classification_report.png)

---

## Tech Stack

* **Language:** Python 3.13
* **Data & Visualization:** `numpy`, `pandas`, `matplotlib`, `seaborn`
* **Machine Learning:** `scikit-learn`, `imbalanced-learn`, `xgboost`
* **Serialization:** `pickle`

---

## Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/lipun1403/](https://github.com/lipun1403/)<Autism-Prediction>.git
cd <Autism-Prediction>
```

### 2. Set Up a Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install numpy pandas seaborn matplotlib scikit-learn imbalanced-learn xgboost jupyter
```

### 3. Train the Model
Run all cells in `autism_prediction.ipynb` to execute EDA, preprocessing, SMOTE, model tuning, and generate `best_model.pkl`, `encoders.pkl`, and `feature_columns.pkl`.

### 4. Run Predictions
Open `predict.ipynb` and pass a dictionary of input features to `predict_autism()`:

```python
sample_input = {
    'A1_Score': 1, 'A2_Score': 1, 'A3_Score': 0, 'A4_Score': 0, 'A5_Score': 1,
    'A6_Score': 1, 'A7_Score': 0, 'A8_Score': 1, 'A9_Score': 0, 'A10_Score': 0,
    'age': 26,
    'gender': 'f',
    'ethnicity': 'White-European',
    'jaundice': 'no',
    'austim': 'no',
    'contry_of_res': 'United States',
    'used_app_before': 'no',
    'result': 5,
    'relation': 'Self'
}

label, prob = predict_autism(sample_input)
print(f"Prediction: {label} (Confidence: {prob * 100:.2f}%)")
```

**Sample Outputs:**
```text
Prediction: No autism traits detected (Confidence: 0.00%)
Prediction: Autism traits detected (Confidence: 54.00%)
```

---

## Disclaimer

This project is strictly for educational and research purposes and is **not** a medical diagnostic tool.
