# Patient_Readmission
A machine learning project focused on predicting hospital patient readmissions using healthcare data. The project follows the end-to-end machine learning process, including data preprocessing, exploratory data analysis, feature selection, model training, and evaluation.

# Project Overview 
A machine learning project focused on predicting hospital patient readmissions using healthcare data. The project follows the end-to-end machine learning process, including data preprocessing, exploratory data analysis, feature selection, model training, and evaluation. Multiple machine learning algorithms are implemented and compared to identify the best-performing model for predicting whether a patient is likely to be readmitted to hospital. The project demonstrates the application of data analytics and predictive modelling to healthcare, supporting data-driven decision-making and improved patient care.

# Project Objectives

- Analyse healthcare data to identify patterns and factors associated with patient readmissions.
- Perform data cleaning and preprocessing to prepare the dataset for modelling.
- Conduct exploratory data analysis to understand the relationships between variables.
- Identify relevant features that influence patient readmission.
- Develop and train multiple machine learning models.
- Evaluate and compare model performance using appropriate classification metrics.
- Identify the best-performing model for predicting hospital readmissions.

# Machine Learning Workflow

**Data Collection:** Load and examine the healthcare dataset.
**Data Preprocessing:** Handle missing values, duplicates, categorical variables, and data inconsistencies.
**Exploratory Data Analysis:** Analyse patient characteristics, healthcare variables, and readmission patterns.
**Feature Selection:** Identify the most relevant variables for predicting readmission.
**Model Development:** Implement and train multiple machine learning classification algorithms.
**Model Evaluation:** Compare model performance using evaluation metrics such as accuracy, precision, recall, F1-score, and confusion matrix.
**Model Selection:** Select the best-performing model based on its predictive performance.

# Technologies and Tools

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

# Key Insights from Exploratory Data Analysis (EDA)

Following data cleaning and feature engineering, exploratory data analysis was conducted to identify patterns, distributions, and relationships within the patient healthcare dataset. The analysis focused on patient demographics, hospital admission characteristics, medical conditions, and readmission patterns.

## Dataset Overview

The cleaned dataset contains 3,000 patient records and 15 columns, including original numerical and categorical variables as well as newly engineered features.

Key observations:
- The dataset contains 3,000 patient records.
- No missing values were identified.
- No duplicate records were found.
- Patient ages range from 18 to 89 years.
- The average patient age is approximately 53 years.
- The dataset contains both numerical and categorical features.

## Patient Demographics

The demographic analysis provided an overview of the patient population.

- The dataset contains a relatively balanced distribution of male with 1555 records and female patients with 1445 records. The Elderly age group represents the largest category, with 1,015 patients and teenagers represent the smallest age group, with 51 patients.

## Hospital Admission Patterns

The analysis of hospital admissions revealed the following:

- Elective admissions account for 1,563 patients (52.1%) while Emergency admissions account for 1,437 patients (47.9%).
- The average length of hospital stay is approximately 15 days. The Long Stay category represents the largest group, with 2,084 patients while the short stay accounts for 388 patients. Most patients fall within the Long Stay category, indicating that extended hospital stays are common in this dataset.

## Medical Conditions and Health Indicators

The feature-engineered medical variables provided additional insight into patient health characteristics.

**Blood Pressure Category**
- High: 2,033 patients.
- Normal: 471 patients.
- Low: 496 patients.

**Blood Sugar Level Category**
- Diabetic: 1,676 patients.
- Normal: 712 patients.
- Prediabetic: 604 patients.
- Low: 8 patients.

**Diagnosis Category**
- Multiple: 1,299 patients.
- Moderate: 1,027 patients.
- Few: 674 patients.

- High blood pressure and diabetic blood sugar categories represent substantial portions of the dataset. Multiple diagnoses also account for the largest diagnosis category.

## Patient Readmission Distribution

The target variable, `Readmission`, was analysed to understand the distribution of patients who were readmitted and those who were not.

- No Readmission accounts for 71.1% with 2,134 patients and Readmission has 866 patients (28.9%). Approximately 29% of patients experienced hospital readmission, while 71.1% were not readmitted. The target variable shows a moderate class imbalance, which is an important consideration when developing and evaluating classification models.

## Readmission Patterns Across Patient Features

The relationship between readmission and selected feature-engineered variables was explored.

- Elderly and Senior patients recorded the highest readmission percentages (30.3%) among the age categories followed by adults (27.6%) and teenagers accounted for the lowest readmission percentage (25.5%).
- Patients in the Medium and Long Stay categories had higher readmission percentages 30.1% and 29.5% respectively, compared to patients in the Short Stay category which accounted for 24.0% of readmission rate..
- The readmission percentages across the blood pressure categories were relatively similar ranging between 29.5% in the normal blood pressure category to low blood pressure with 26.4% readmission rate.
- Patients in the Multiple Diagnosis category accounted for the highest readmission percentage (29.7%) and patients in the moderate diagnosis category accounted for the lowest readmission rate (27.7%).
- The Prediabetic and Diabetic categories recorded higher readmission percentages (30.1% and 29.5%) than the Normal category (26.4%). However, the Low category contains only eight patients, so its percentage should be interpreted cautiously.

## Key Findings and Implications for Machine Learning

The exploratory data analysis highlighted several patterns that informed the subsequent machine learning process:

1. **Age:** Older patient groups recorded higher readmission percentages, suggesting that age group may be worth investigating as a predictive feature.
2. **Length of Stay:** Medium and Long Stay categories showed higher readmission percentages than Short Stay.
3. **Medical Conditions:** Patients in the Multiple Diagnosis category recorded a slightly higher readmission percentage.
4. **Blood Sugar Levels:** The Prediabetic and Diabetic categories showed higher readmission percentages compared to the Normal category.
5. **Target Distribution:** The readmission target contains 28.9% positive cases and 71.1% negative cases, making appropriate model evaluation particularly important.

These findings provide an initial understanding of the dataset and help identify variables worth investigating during model development.

# Data Encoding and Preparation for Machine Learning

Following data cleaning, feature engineering, and exploratory data analysis, the dataset was prepared for machine learning. This stage involved transforming categorical variables into numerical representations to make the data suitable for machine learning algorithms.

## Feature Selection

Relevant features were identified for predicting hospital patient readmissions. The target variable, `Readmission`, was separated from the independent variables to establish the prediction objective. Patient identifiers were excluded from the modelling process because they serve as unique identifiers rather than meaningful predictive features.

## Categorical Feature Encoding

Machine learning algorithms generally require numerical input. Therefore, categorical variables were transformed into numerical values using the LabelEncoder() function from the Scikit-learn library.

The encoding process was applied to categorical features such as:
- Gender
- Admission Type
- Age Group
- Stay Category
- Blood Pressure Category
- Blood Sugar Level Category
- Diagnosis Category

The encoding approach was selected based on the characteristics of each variable to ensure that categorical information was represented appropriately.

## Target Variable Preparation

The target variable, `Readmission`, represents whether a patient was readmitted to hospital. Readmission was manually encoded using Pandas .map() to assign specific numerical values to each category.

It was prepared as a binary classification target:

- 0 – No Readmission
- 1 – Readmission

This enabled the machine learning models to learn patterns associated with hospital readmission and predict the likelihood of a patient belonging to either class.

## Feature Selection
After encoding the categorical variables, the dataset was divided into independent variables (X) and the dependent variable (y). The target variable was defined as Readmission_encoded, which represents whether a patient was readmitted to hospital. The independent variables (X) contained the remaining features used by the machine learning models to predict patient readmission.

## Training and Testing Data Split

The dataset was divided into training and testing subsets using Scikit-learn's train_test_split() function. An 80:20 split was implemented, allocating 80% of the dataset for model training and 20% for model testing. The following parameters were applied:

- test_size = 0.2: Allocates 20% of the dataset for testing.
- random_state = 42: Ensures reproducibility by maintaining the same data split when the code is executed again.
- stratify = y: Maintains the original distribution of the target classes across the training and testing datasets.

## Feature Scaling

After performing the train-test split, feature scaling was applied to standardise the numerical features using Scikit-learn's StandardScaler(). Standardisation transforms numerical features to have a mean of approximately 0 and a standard deviation of 1. This ensures that features with larger numerical ranges do not disproportionately influence machine learning algorithms that are sensitive to feature magnitudes.

# Machine Learning Model Development and Evaluation

Following data preprocessing, categorical encoding, feature selection, train-test splitting, and feature scaling, multiple machine learning classification algorithms were implemented to predict hospital patient readmissions.

The objective was to train, evaluate, and compare different classification models to identify the algorithm that performs best in predicting whether a patient is likely to be readmitted to hospital.

## Machine Learning Algorithms

Seven classification algorithms were implemented and evaluated:

| Algorithm | Description |
|---|---|
| Logistic Regression | A classification algorithm used to estimate the probability of patient readmission. |
| Decision Tree | Uses decision rules to classify patients based on their characteristics. |
| Random Forest | Combines multiple decision trees to improve predictive performance. |
| Support Vector Classifier (SVC) | Identifies decision boundaries that separate different patient outcome classes. |
| K-Nearest Neighbors (KNN) | Classifies patients based on similarities with neighbouring data points. |
| Gaussian Naive Bayes | Uses probability and Bayes' theorem to predict patient readmission. |
| Gradient Boosting | Combines sequential decision trees to improve classification performance. |

## Model Training

The seven classification algorithms were defined using Scikit-learn and stored in a dictionary to simplify model training and evaluation. Each model was trained using the training dataset (`X_train`, `y_train`) and evaluated using the testing dataset (`X_test`, `y_test`).

The following approach was implemented:

1. Initialise the selected classification algorithms.
2. Train each model using the training dataset.
3. Generate predictions using the testing dataset.
4. Calculate the evaluation metrics.
5. Generate classification reports.
6. Calculate and visualise confusion matrices.
7. Store the evaluation results for comparison.

The models were implemented using a loop to ensure consistency in the training and evaluation process.

## Model Evaluation Metrics

Four evaluation metrics were used to assess and compare the performance of the classification algorithms.

**Accuracy**: Measures the overall proportion of correctly predicted patient outcomes.

**Precision**: Measures how many patients predicted as readmitted were actually readmitted.

**Recall**: Measures how many of the patients who were actually readmitted were correctly identified by the model.

**F1-Score**: Represents the harmonic mean of precision and recall, providing a balance between the two metrics. These metrics were particularly important because the dataset contained an unequal distribution of readmission outcomes, with 71.1% of patients not readmitted and 28.9% readmitted.

## Classification Reports

A classification report was generated for each algorithm using Scikit-learn's `classification_report()` function.

The classification reports provided detailed performance measurements for both target classes:

- Precision
- Recall
- F1-Score
- Support

This allowed for a more detailed assessment of how effectively each algorithm identified patients who were readmitted and those who were not.

## Confusion Matrix Analysis

Confusion matrices were generated and visualised for all seven classification models using Scikit-learn's `confusion_matrix()` and `ConfusionMatrixDisplay()` functions.

The confusion matrices provided insight into four classification outcomes:

- **True Positive (TP):** Patients correctly predicted as readmitted.
- **True Negative (TN):** Patients correctly predicted as not readmitted.
- **False Positive (FP):** Patients incorrectly predicted as readmitted.
- **False Negative (FN):** Patients incorrectly predicted as not readmitted.

In healthcare prediction, False Negatives are particularly important because they represent patients who were readmitted but were not identified by the model.

Therefore, recall was considered an important evaluation metric when assessing the models' ability to identify patients at risk of readmission.

## Model Performance Comparison

The evaluation results from all seven algorithms were stored in a dictionary called `evaluation_results`.

The models were compared using the following metrics:

| Evaluation Metric | Purpose |
|---|---|
| Accuracy | Overall prediction correctness |
| Precision | Reliability of positive readmission predictions |
| Recall | Ability to identify actual readmissions |
| F1-Score | Balance between precision and recall |

The results were formatted to four decimal places to make model performance comparisons easier.

## Model Selection

The best-performing model will identified based on the evaluation results, considering its ability to correctly identify patients who are likely to be readmitted. Particular attention will be given to recall and F1-score, alongside accuracy and precision, to ensure that model selection considers both overall performance and the identification of readmitted patients.

## Conclusion

Seven machine learning classification algorithms were implemented to investigate their effectiveness in predicting hospital patient readmissions. The models were trained and evaluated using a consistent process involving classification reports, confusion matrices, and multiple performance metrics. The evaluation results provide a basis for comparing the algorithms and selecting the most suitable model for the patient readmission prediction task.
