Curriculum–Industry Skill Feature Store Using Feast
1. Student Details

Name: Vikash Kumar Sah
Register Number: 231FA04F67
Section: 15

GitHub Repository: Your repository contains the Titanic dataset used for this implementation.

2. Problem Statement

The objective of this implementation is to convert the Titanic passenger dataset into a simple Feast-based feature store and demonstrate how engineered features can be consistently stored, retrieved historically, materialized into an online store, and consumed by a machine-learning model.

The implementation demonstrates the complete feature-store workflow:

Titanic Dataset → Feature Engineering → Parquet Offline Data → Feast FeatureView → Historical Retrieval → Model Training → Materialization → Online Store → Online Retrieval → Prediction

The assignment specifically requires feature engineering, Feast entity creation, data-source creation, FeatureView creation, registration using feast apply, historical retrieval, online-store materialization, online retrieval, and use of Feast features in a machine-learning model.

3. Dataset
Dataset Used

Titanic Dataset

The dataset contains 891 passenger records and 12 original columns.

Original Dataset Columns
Column	Description
PassengerId	Unique passenger identifier
Survived	Target variable: 0 = did not survive, 1 = survived
Pclass	Passenger class
Name	Passenger name
Sex	Passenger gender
Age	Passenger age
SibSp	Number of siblings/spouses aboard
Parch	Number of parents/children aboard
Ticket	Ticket number
Fare	Ticket fare
Cabin	Cabin number
Embarked	Port of embarkation
Target

The target variable is:

Survived

0 → Passenger did not survive
1 → Passenger survived

The notebook confirms that the dataset has 891 rows and 12 columns and identifies missing values in Age, Cabin, and Embarked.

4. Feature Engineering

The notebook performs simple feature engineering before storing the data in Feast.

The final Feast features are:

pclass
sex_encoded
age
fare
family_size
is_alone

The assignment requires every Feast feature and its meaning to be documented.

Feature Description
Feature	Type	Meaning
pclass	Int64	Passenger's ticket class: 1, 2, or 3
sex_encoded	Int64	Gender encoded as male = 0, female = 1
age	Float32	Passenger age; missing values replaced by median age
fare	Float32	Passenger ticket fare
family_size	Int64	Total family members aboard including the passenger
is_alone	Int64	1 if passenger travelled alone, otherwise 0


5. How family_size Was Calculated

One important derived feature is:

family_size = SibSp + Parch + 1

The +1 represents the passenger themselves.

For example, if:

SibSp = 1
Parch = 2

then:

family_size = 1 + 2 + 1
            = 4

This feature provides the model with information about the passenger's travelling family group.


6. How is_alone Was Calculated

The is_alone feature was derived from family_size.

is_alone = 1  if family_size == 1
           0  otherwise

Therefore:

family_size = 1 → is_alone = 1
family_size > 1 → is_alone = 0


7. Handling Missing Values

The dataset contains missing values, particularly in Age.

The notebook replaces missing age values with the median:

df["Age"] = df["Age"].fillna(df["Age"].median())

Fare is also filled using its median:

df["Fare"] = df["Fare"].fillna(df["Fare"].median())

Gender is converted into a numerical representation:

male → 0
female → 1


8. Feast Entity
Entity: passenger

The Feast entity is:

passenger

Its join key is:

passenger_id

The entity represents an individual Titanic passenger.

The implementation defines it conceptually as:

passenger = Entity(
    name="passenger",
    join_keys=["passenger_id"],
    description="Titanic passenger"
)

Therefore:

Entity = passenger

Join Key = passenger_id

9. Feast Data Source

The Feast data source is:

titanic_source

It reads the engineered feature data from:

data/titanic_features.parquet

The timestamp column is:

event_timestamp

and the creation timestamp is:

created_timestamp

The Parquet file acts as the source for the offline feature data.

10. FeatureView

The FeatureView is:

titanic_features

It belongs to the passenger entity.

The FeatureView contains:

pclass
sex_encoded
age
fare
family_size
is_alone

The FeatureView is configured with:

online = True

This means that its features can also be materialized into the online store.

11. Feature Service

The implementation creates a Feature Service named:

titanic_survival_service

It contains:

titanic_features

The Feature Service provides a consistent set of features that can be requested by the ML model.

12. Artificial Event Timestamp

The Titanic dataset is not naturally a time-series dataset. Feast nevertheless requires timestamps for point-in-time historical retrieval.

Therefore, the notebook creates artificial timestamps beginning at:

1912-01-01 00:00:00 UTC

and adds the passenger ID in seconds.

For example:

Passenger 1 → 1912-01-01 00:00:01
Passenger 2 → 1912-01-01 00:00:02
Passenger 3 → 1912-01-01 00:00:03

The notebook explicitly identifies these as artificial timestamps for classroom demonstration.

This is an important limitation because the timestamps do not represent actual Titanic event times.

13. Original Dataset vs Feature Dataset
Original Dataset

The original Titanic dataset contains:

891 rows
12 columns

It includes raw information such as:

Name
Sex
Age
SibSp
Parch
Ticket
Fare
Cabin
Embarked
Feature Dataset

The engineered feature dataset contains:

passenger_id
event_timestamp
created_timestamp
pclass
sex_encoded
age
fare
family_size
is_alone

The target survived is kept separately as the label.

Main Difference

The original dataset contains raw passenger information, whereas the feature dataset contains cleaned, transformed, numerical features designed for machine-learning consumption and Feast storage.

14. Offline Store

The offline store is used to maintain feature data that can be retrieved for historical analysis and model training.

In this implementation:

Parquet

is used for offline feature data.

The feature data is stored as:

data/titanic_features.parquet

The offline store is important because training requires historical feature values corresponding to particular entities and timestamps.

The assignment specifically requires explaining the purpose of the offline store.

15. Online Store

The online store is used to provide feature values quickly for prediction/inference.

This implementation uses:

SQLite

as the online store.

The configuration is:

data/online_store.db

After materialization, features can be retrieved using:

store.get_online_features()

This allows the model to obtain feature values for a passenger without manually calculating them again.

16. Purpose of feast apply

feast apply registers the Feast objects defined in the repository.

It creates/registers:

Project
Entity
FeatureView
Feature Service
Required online-store structures

In your notebook, feast apply successfully created:

titanic_project
passenger
titanic_features
titanic_survival_service

It also created the SQLite table:

titanic_project_titanic_features

Therefore:

feast apply synchronizes the Python feature definitions with the Feast registry and infrastructure.

17. What Does Materialization Do?

Materialization copies feature values from the historical/offline source into the online store.

The notebook runs:

feast materialize

for:

1912-01-01 → 1912-01-02

The result is that the Titanic feature values become available in the SQLite online store.

After materialization, the application can perform:

store.get_online_features()

to retrieve features for a passenger.

18. Historical Feature Retrieval

Historical features are retrieved using:

store.get_historical_features(
    entity_df=entity_df,
    features=feature_service
).to_df()

The resulting training dataset contains:

passenger_id
event_timestamp
survived
pclass
sex_encoded
age
fare
family_size
is_alone

Example:

passenger_id	survived	pclass	sex_encoded	age	fare	family_size	is_alone
1	0	3	0	22	7.25	2	0
2	1	1	1	38	71.28	2	0
3	1	3	1	26	7.93	1	1
4	1	1	1	35	53.10	2	0
5	0	3	0	35	8.05	1	1
19. Machine Learning Model

The notebook uses:

DecisionTreeClassifier

with:

max_depth = 4
random_state = 42

The model uses the following six Feast features:

pclass
sex_encoded
age
fare
family_size
is_alone

The data is split into:

80% training
20% testing

using:

train_test_split(
    test_size=0.20,
    random_state=42,
    stratify=y
)
20. Model Accuracy

The model achieved:

77.65% accuracy

The notebook output is:

Accuracy: 77.65 %

This demonstrates that the machine-learning model successfully received its training features through Feast historical feature retrieval.

21. Online Feature Retrieval

The notebook retrieves online features for:

passenger_id = 25

The retrieved features are:

Feature	Value
passenger_id	25
family_size	5
fare	21.075
pclass	3
sex_encoded	1
is_alone	0
age	8.0

So the online feature vector is effectively:

[3, 1, 8.0, 21.075, 5, 0]
22. Final Online Prediction

The final Decision Tree model was trained using all historical data and then used with the online features for passenger 25.

The result was:

Predicted Survival = 0

Therefore, the model predicts that Passenger 25 would not survive.

23. Multiple Passenger Online Retrieval

The notebook also retrieves online features for:

Passenger 10
Passenger 20
Passenger 30
Passenger 40

The resulting predictions are:

Passenger ID	Predicted Survival
10	1
20	1
30	0
40	1

Therefore:

Passenger 10 → Survived
Passenger 20 → Survived
Passenger 30 → Did not survive
Passenger 40 → Survived
24. Advantage of Feast

Retrieving features through Feast has several advantages over manually calculating features separately during training and prediction.

1. Feature consistency

The same feature definitions can be used during training and inference.

For example:

family_size
sex_encoded
is_alone

are defined once and reused.

2. Reduced training-serving skew

Manually implementing feature calculations separately for training and production can result in different calculations.

Feast provides a centralized feature definition.

3. Historical feature retrieval

Feast can retrieve features corresponding to historical timestamps, which is useful for model training.

4. Online retrieval

The same features can be materialized into an online store and retrieved quickly during prediction.

5. Centralized feature management

Features are organized through entities, FeatureViews and Feature Services instead of being scattered across multiple scripts.

25. Two Limitations of the Current Dataset
Limitation 1: Missing Values

The dataset contains significant missing values, particularly:

Age
Cabin
Embarked

For example, Cabin contains many missing entries.

The current implementation handles Age and Fare using median imputation but does not use Cabin and Embarked in the FeatureView.

Limitation 2: Artificial Timestamps

Titanic is not naturally a time-series dataset.

Therefore, the implementation creates artificial timestamps based on passenger_id.

These timestamps are useful for demonstrating Feast's point-in-time functionality but do not represent real-world event times.

26. Two Ways to Improve the Feature Store
Improvement 1: Add More Features

Additional engineered features could be created from the original Titanic data, such as:

cabin_known
embarked_encoded
ticket_group_size
family_survival_rate
title
fare_per_person

These could improve the information available to the ML model.

Improvement 2: Use Real Event Timestamps

For a production-quality feature store, the dataset should contain genuine timestamps associated with feature observations.

This would make historical retrieval and point-in-time joins more meaningful.

27. Feast Architecture

You can put the following architecture in your README:

                 Titanic Original Dataset
                          |
                          ↓
                 Feature Engineering
                          |
                          ↓
              titanic_features.parquet
                   (Offline Data)
                          |
                          ↓
                  Feast FeatureView
                          |
             ┌────────────┴────────────┐
             ↓                         ↓
     Historical Retrieval        Materialization
             ↓                         ↓
      Model Training             SQLite Online Store
                                       |
                                       ↓
                                Online Retrieval
                                       |
                                       ↓
                                   Prediction
28. Repository Structure

Your Feast repository can be documented as:

titanic_feast/
│
├── feature_store.yaml
├── features.py
│
└── data/
    ├── titanic_features.parquet
    ├── registry.db
    └── online_store.db
feature_store.yaml

Defines:

Feast project
Registry
Provider
Offline store
Online store
features.py

Defines:

Entity
Data Source
FeatureView
Feature Service
titanic_features.parquet

Stores the engineered historical features.

registry.db

Stores Feast metadata/registry information.

online_store.db

Stores materialized online features.

29. Required Analysis — Direct Answers

These are the short answers you can directly put under the assignment's 11 questions.

1. What is the entity in your Feast implementation?

The entity is passenger, representing an individual Titanic passenger. Its join key is passenger_id.

2. List the features stored in your FeatureView.

The FeatureView titanic_features stores:

pclass
sex_encoded
age
fare
family_size
is_alone
3. Explain how one feature was calculated.

family_size was calculated as:

family_size = SibSp + Parch + 1

The additional 1 represents the passenger themselves.

4. What is the difference between your original dataset and the feature dataset?

The original dataset contains raw passenger information, while the feature dataset contains cleaned and transformed numerical features designed for ML and Feast. The target survived is maintained separately.

5. What is the purpose of the offline store?

The offline store maintains historical feature data used for training and historical feature retrieval.

6. What is the purpose of the online store?

The online store provides quickly accessible feature values during model inference/prediction.

7. What is the purpose of feast apply?

feast apply registers and applies the Entity, FeatureView, Feature Service and other Feast definitions to the feature store.

8. What does materialization do?

Materialization copies feature values from the offline source into the online store so they can be retrieved during online inference.

9. What is the advantage of retrieving features through Feast instead of manually calculating them separately during training and prediction?

Feast provides centralized and consistent feature definitions, supports historical retrieval, reduces training-serving skew, and allows the same features to be used for both training and online prediction.

10. State two limitations of your current dataset.
The dataset contains missing values, especially in Age, Cabin, and Embarked.
The dataset does not naturally contain event timestamps, so artificial timestamps were created for the Feast demonstration.
11. State two ways your feature store could be improved when more evidence becomes available.
Add more engineered features such as ticket-group size, cabin availability, and encoded embarkation information.
Replace artificial timestamps with genuine event timestamps and use more realistic historical feature data.
30. Results
Requirement	Result
Dataset	Titanic
Records	891
Original columns	12
Feast Entity	passenger
Join Key	passenger_id
FeatureView	titanic_features
Feature Service	titanic_survival_service
Offline data	Parquet
Online store	SQLite
ML model	Decision Tree
Train/Test split	80/20
Model accuracy	77.65%
Online test passenger	Passenger 25
Passenger 25 prediction	0 — Did not survive
Passenger 10 prediction	1 — Survived
Passenger 20 prediction	1 — Survived
Passenger 30 prediction	0 — Did not survive
Passenger 40 prediction	1 — Survived
