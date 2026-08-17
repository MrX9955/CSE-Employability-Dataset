# Curriculum-Industry Skill Gap Feature Store Using Feast

A simple **Feast-based feature store** implementation using the **Titanic dataset** to demonstrate feature engineering, historical feature retrieval, online feature retrieval, materialization, and machine-learning prediction.

---

## Student Details

| Field | Details |
|---|---|
| **Name** | `VIKASH KUMAR SAH` |
| **Register Number** | `231FA04F67` |
| **Section** | `15` |
| **Project** | MLOps – Feast Skill Gap |
| **Dataset** | Titanic Dataset |

---

## Problem Statement

Feature stores provide a centralized and consistent way to manage machine-learning features across training and inference.

This project converts the **Titanic passenger dataset** into a simple **Feast-based feature store**. The implementation demonstrates feature engineering, Feast entity creation, data-source creation, FeatureView creation, registration using `feast apply`, historical feature retrieval, materialization into an online store, online feature retrieval, and the use of Feast features in a machine-learning model.

> **Dataset note:** The CLA assignment describes a curriculum-industry skill-gap dataset. This implementation uses the Titanic dataset supplied for this project while following the same required Feast workflow.

---

## Objectives

1. Load and preprocess the Titanic dataset.
2. Perform feature engineering on the raw passenger data.
3. Store engineered features in Parquet format.
4. Create a Feast entity.
5. Create a Feast data source.
6. Create a Feast FeatureView.
7. Register the feature definitions using `feast apply`.
8. Retrieve historical features using Feast.
9. Train a machine-learning model using Feast features.
10. Materialize features into a SQLite online store.
11. Retrieve online features using Feast.
12. Generate a final prediction using retrieved online features.

---

# Dataset

## Dataset Name

**Titanic Dataset**

The dataset contains information about passengers aboard the RMS Titanic.

### Dataset Size

- **Rows:** 891
- **Original Columns:** 12
- **Target:** `Survived`

### Dataset Columns

| Column | Description |
|---|---|
| `PassengerId` | Unique identifier for each passenger |
| `Survived` | Target variable; 0 = did not survive, 1 = survived |
| `Pclass` | Passenger class |
| `Name` | Passenger name |
| `Sex` | Passenger gender |
| `Age` | Passenger age |
| `SibSp` | Number of siblings/spouses aboard |
| `Parch` | Number of parents/children aboard |
| `Ticket` | Ticket number |
| `Fare` | Passenger fare |
| `Cabin` | Cabin number |
| `Embarked` | Port of embarkation |

### Target

```text
Survived
```

```text
0 = Did Not Survive
1 = Survived
```

### Dataset Source

GitHub Repository:

https://github.com/MrX9955/231FA04F67-MLOps-Feast-SkillGap

Dataset:

https://github.com/MrX9955/231FA04F67-MLOps-Feast-SkillGap/blob/main/Titanic-Dataset.csv

---

# Feature Engineering

The raw Titanic dataset is transformed into numerical features suitable for machine-learning and Feast.

## Feast Features

| Feature | Data Type | Meaning |
|---|---|---|
| `pclass` | Int64 | Passenger class |
| `sex_encoded` | Int64 | Encoded passenger gender |
| `age` | Float32 | Passenger age after missing-value handling |
| `fare` | Float32 | Passenger ticket fare |
| `family_size` | Int64 | Total family members travelling together |
| `is_alone` | Int64 | Indicates whether the passenger travelled alone |

## 1. Passenger Class

The original `Pclass` column is stored as `pclass`.

```text
1 = First Class
2 = Second Class
3 = Third Class
```

## 2. Gender Encoding

```text
male   → 0
female → 1
```

The resulting feature is `sex_encoded`.

## 3. Age

The original `Age` column is converted to `age`. Missing age values are replaced using the median age.

## 4. Fare

The original `Fare` column is stored as `fare`. Missing fare values are handled using median imputation.

## 5. Family Size

```text
family_size = SibSp + Parch + 1
```

The additional `1` represents the passenger themselves.

## 6. Is Alone

```text
if family_size == 1:
    is_alone = 1
else:
    is_alone = 0
```

```text
1 = Passenger travelled alone
0 = Passenger travelled with family
```

---

# Original Dataset vs Feature Dataset

The **original dataset** contains raw passenger information such as name, gender, age, ticket, cabin, and embarkation details.

The **feature dataset** contains cleaned and engineered numerical features used by Feast and the machine-learning model.

The engineered feature data is stored as:

```text
data/titanic_features.parquet
```

The Parquet file is used as the offline data source for Feast.

---

# Feast Architecture

```text
Original Titanic Dataset
        │
        ▼
Feature Engineering
        │
        ▼
Parquet Offline Data
        │
        ▼
Feast FeatureView
        │
        ├──────────────────────┐
        ▼                      ▼
Historical Features      Materialization
        │                      │
        ▼                      ▼
Model Training           SQLite Online Store
                               │
                               ▼
                       Online Feature Retrieval
                               │
                               ▼
                           Prediction
```

---

# Feast Implementation

## 1. Feast Entity

The entity used in this project is:

```text
passenger
```

The join key is:

```text
passenger_id
```

`passenger_id` uniquely identifies each Titanic passenger.

## 2. Data Source

The Feast data source is an engineered Parquet file:

```text
data/titanic_features.parquet
```

The timestamp column used by Feast is:

```text
event_timestamp
```

A `created_timestamp` column is also maintained.

### Artificial Event Timestamp

The Titanic dataset does not naturally contain a suitable event timestamp for Feast point-in-time retrieval. Therefore, artificial timestamps were generated for demonstration purposes, beginning from:

```text
1912-01-01 00:00:00 UTC
```

These timestamps are used only to demonstrate Feast historical retrieval.

## 3. FeatureView

The FeatureView is named:

```text
titanic_features
```

It contains:

```text
pclass
sex_encoded
age
fare
family_size
is_alone
```

The FeatureView is associated with the `passenger` entity.

## 4. Feature Service

The Feature Service is named:

```text
titanic_survival_service
```

It contains the `titanic_features` FeatureView.

## 5. Feast Configuration

The project uses the local Feast provider. Offline data is stored in Parquet and the online store uses SQLite.

```yaml
project: titanic_project
provider: local
registry: data/registry.db

online_store:
    type: sqlite
    path: data/online_store.db

offline_store:
    type: file
```

---

# Registration Using `feast apply`

The Feast definitions are registered using:

```bash
feast apply
```

This processes and registers the Entity, Data Source, FeatureView, and Feature Service.

---

# Historical Feature Retrieval

Historical features are retrieved using:

```python
store.get_historical_features()
```

The historical feature dataset contains the passenger entity, timestamp, target, and Feast-managed features:

```text
passenger_id
event_timestamp
survived
pclass
sex_encoded
age
fare
family_size
is_alone
```

These features are used for machine-learning model training.

---

# Machine Learning Model

A **Decision Tree Classifier** is used as the machine-learning model.

Configuration:

```text
max_depth = 4
random_state = 42
```

### Features Used

```text
pclass
sex_encoded
age
fare
family_size
is_alone
```

### Target

```text
survived
```

## Training/Test Split

```text
Training Data: 80%
Testing Data: 20%
```

The split uses `random_state = 42` and `stratify = y`.

## Model Accuracy

```text
77.65%
```

---

# Materialization

The FeatureView is materialized into the SQLite online store using Feast.

```text
Parquet Offline Data
        ↓
Materialization
        ↓
SQLite Online Store
```

Materialization makes the feature values available for low-latency online retrieval.

---

# Online Feature Retrieval

Online features are retrieved using:

```python
store.get_online_features()
```

The test entity is:

```text
Passenger ID = 25
```

### Retrieved Online Features

| Feature | Value |
|---|---:|
| `passenger_id` | 25 |
| `pclass` | 3 |
| `sex_encoded` | 1 |
| `age` | 8.0 |
| `fare` | 21.075 |
| `family_size` | 5 |
| `is_alone` | 0 |

Feature vector:

```text
[3, 1, 8.0, 21.075, 5, 0]
```

---

# Final Prediction

For Passenger ID `25`, the online features were retrieved from the Feast online store and passed to the trained Decision Tree model.

```text
Prediction = 0
```

Therefore:

```text
Result = Did Not Survive
```

---

# Multiple Online Predictions

| Passenger ID | Prediction |
|---:|---|
| 10 | 1 – Survived |
| 20 | 1 – Survived |
| 30 | 0 – Did Not Survive |
| 40 | 1 – Survived |

---

# Results

## Historical Feature Output

| Passenger ID | Survived | Pclass | Sex Encoded | Age | Fare | Family Size | Is Alone |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 3 | 0 | 22.0 | 7.250 | 2 | 0 |
| 2 | 1 | 1 | 1 | 38.0 | 71.283 | 2 | 0 |
| 3 | 1 | 3 | 1 | 26.0 | 7.925 | 1 | 1 |
| 4 | 1 | 1 | 1 | 35.0 | 53.100 | 2 | 0 |
| 5 | 0 | 3 | 0 | 35.0 | 8.050 | 1 | 1 |

## Model Accuracy

```text
Decision Tree Accuracy: 77.65%
```

## Online Feature Output

For Passenger 25:

```text
pclass       = 3
sex_encoded  = 1
age          = 8.0
fare         = 21.075
family_size  = 5
is_alone     = 0
```

## Final Prediction

```text
Passenger ID = 25
Prediction   = 0
Result       = Did Not Survive
```

---

# Required Analysis

## 1. What is the entity in your Feast implementation?

The entity is `passenger`, representing an individual Titanic passenger. The join key is `passenger_id`.

## 2. List the features stored in your FeatureView.

The `titanic_features` FeatureView contains:

```text
pclass
sex_encoded
age
fare
family_size
is_alone
```

## 3. Explain how one feature was calculated.

`family_size` was calculated as:

```text
family_size = SibSp + Parch + 1
```

The additional `1` represents the passenger themselves.

## 4. What is the difference between your original dataset and the feature dataset?

The original Titanic dataset contains raw passenger information. The feature dataset contains cleaned and transformed numerical features suitable for machine-learning and Feast retrieval.

Examples:

```text
Sex → sex_encoded
SibSp + Parch + 1 → family_size
family_size → is_alone
```

## 5. What is the purpose of the offline store?

The offline store maintains historical feature data used for historical retrieval, model training, point-in-time retrieval, and feature analysis. Parquet is used for offline storage in this project.

## 6. What is the purpose of the online store?

The online store provides fast access to feature values during model inference. SQLite is used as the online store in this project.

## 7. What is the purpose of `feast apply`?

`feast apply` registers and applies the Feast definitions. It processes the Entity, Data Source, FeatureView, and Feature Service definitions and updates the Feast registry.

## 8. What does materialization do?

Materialization transfers feature values from the offline data source into the online store.

```text
Parquet Offline Data
        ↓
Materialization
        ↓
SQLite Online Store
```

This makes feature values available for online retrieval.

## 9. What is the advantage of retrieving features through Feast instead of manually calculating them separately during training and prediction?

Feast provides centralized feature definitions that can be used consistently for training and prediction. This reduces duplicate feature-calculation logic, reduces training-serving skew, and provides both historical and online feature retrieval.

## 10. State two limitations of your current dataset.

### Limitation 1 — Missing Values

The Titanic dataset contains missing values, particularly in `Age`, `Cabin`, and `Embarked`. Selected missing values are handled during preprocessing.

### Limitation 2 — Artificial Timestamps

The Titanic dataset does not naturally contain event timestamps appropriate for Feast point-in-time retrieval. Artificial timestamps were therefore generated for this demonstration.

## 11. State two ways your feature store could be improved.

### Improvement 1 — Add More Engineered Features

Additional features could include:

- `cabin_known`
- `embarked_encoded`
- `ticket_group_size`
- `fare_per_person`
- Passenger title
- Family survival statistics

### Improvement 2 — Use Real Timestamped Data

A production feature store should use genuine event timestamps rather than artificial timestamps, making historical retrieval and point-in-time joins more meaningful.

---

# Project Structure

```text
231FA04F67-MLOps-Feast-SkillGap/
│
├── Titanic-Dataset.csv
├── Feast.ipynb
├── README.md
│
├── data/
│   ├── titanic_features.parquet
│   ├── registry.db
│   └── online_store.db
│
├── feature_store/
│   ├── feature_store.yaml
│   └── definitions.py
│
├── outputs/
│   ├── historical_features.csv
│   ├── online_features.json
│   ├── model_accuracy.txt
│   ├── prediction.txt
│   └── titanic_survival_model.joblib
│
├── src/
│   ├── historical_retrieval.py
│   ├── train_model.py
│   ├── online_retrieval.py
│   └── final_prediction.py
│
├── requirements.txt
└── .gitignore
```

> Keep only the files that actually exist in your repository; this structure is the recommended organization for the complete implementation.

---

# Technologies Used

- Python
- Pandas
- NumPy
- PyArrow
- Feast
- Scikit-learn
- Decision Tree Classifier
- SQLite
- Parquet
- Jupyter Notebook / Google Colab
- GitHub

---

# How to Run

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Navigate to the Feast Repository

```bash
cd feature_store
```

## 3. Apply Feast Definitions

```bash
feast apply
```

## 4. Return to the Project Root

```bash
cd ..
```

## 5. Retrieve Historical Features

```bash
python src/historical_retrieval.py
```

## 6. Train the ML Model

```bash
python src/train_model.py
```

## 7. Materialize Features

```bash
cd feature_store
feast materialize-incremental "<timestamp>"
cd ..
```

## 8. Retrieve Online Features

```bash
python src/online_retrieval.py
```

## 9. Generate Final Prediction

```bash
python src/final_prediction.py
```

> If the implementation is being run directly from `Feast.ipynb`, the notebook can be used to execute these steps instead of separate Python scripts.

---

# Results Summary

| Component | Result |
|---|---|
| Dataset | Titanic |
| Dataset size | 891 passengers |
| Original columns | 12 |
| Feast Entity | `passenger` |
| Join Key | `passenger_id` |
| FeatureView | `titanic_features` |
| Feature Service | `titanic_survival_service` |
| Feast features | 6 |
| Offline data | Parquet |
| Online store | SQLite |
| ML model | Decision Tree Classifier |
| Train/Test split | 80% / 20% |
| Model accuracy | **77.65%** |
| Online test entity | Passenger `25` |
| Online retrieval | Successful |
| Final prediction | **0** |
| Final result | **Did Not Survive** |

---

# Conclusion

This project demonstrates how the Titanic dataset can be converted into a simple **Feast-based feature store**.

The project performs feature engineering, stores engineered features as Parquet, defines a Feast entity and FeatureView, registers the definitions using `feast apply`, retrieves historical features for machine-learning, trains a Decision Tree model with **77.65% accuracy**, materializes features into a SQLite online store, retrieves online features, and generates a final prediction.

For **Passenger 25**, the model predicted:

```text
Did Not Survive
```

The project demonstrates the main advantages of Feast: centralized feature definitions, consistent feature retrieval between training and inference, historical feature retrieval, and online feature serving.

Future improvements can include adding richer engineered features and using real timestamped data for more realistic point-in-time feature retrieval.

---

# GitHub Repository

**Repository:**

https://github.com/MrX9955/231FA04F67-MLOps-Feast-SkillGap

**Titanic Dataset:**

https://github.com/MrX9955/231FA04F67-MLOps-Feast-SkillGap/blob/main/Titanic-Dataset.csv
