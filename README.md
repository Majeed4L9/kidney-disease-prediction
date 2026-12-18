\# Overview



Welcome to my machine learning classification project focused on predicting \*\*Chronic Kidney Disease (CKD)\*\* using clinical and laboratory patient data. CKD affects roughly 850 million people worldwide and frequently progresses silently during its early stages, making early, accurate risk screening critical for timely medical intervention. This project comparatively evaluates a linear statistical baseline (\*\*Logistic Regression\*\*) against a non-linear tree ensemble (\*\*Random Forest\*\*) inside a strict, leakage-free Scikit-Learn preprocessing pipeline.



The dataset sourced from Kaggle's \[Chronic Kidney Disease Dataset](https://kaggle.com) contains 400 retrospective hospital patient records across 24 predictive clinical attributes (250 CKD-positive cases and 150 non-CKD controls). Because missing a true CKD diagnosis carries severe clinical consequences, model performance is evaluated across \*\*Recall (Sensitivity)\*\*, \*\*Precision\*\*, \*\*F1-Score\*\*, \*\*ROC-AUC\*\*, and \*\*PR-AUC\*\*, paired with post-hoc feature explainability.



\# The Questions



Below are the key questions I set out to answer in this project:



1\. What target class proportions and missing-data patterns exist across the 24 clinical and laboratory attributes?

2\. Which numerical biomarkers and categorical comorbidities show the strongest statistical associations with Chronic Kidney Disease?

3\. How do \*\*Logistic Regression\*\* and \*\*Random Forest\*\* compare during Stratified Five-Fold Cross-Validation and unseen hold-out testing when trained inside a leak-free preprocessing pipeline?

4\. Which clinical biomarkers drive classification decisions across both models, and how do linear log-odds weights compare with tree-based Gini feature importance?



\# Tools I Used



For this end-to-end clinical classification workflow, I utilized the following Python stack:



\* \*\*Python:\*\* The core programming language used for data sanitization, exploratory analysis, pipeline construction, and evaluation.

&#x20; \* \*\*Pandas \& NumPy:\*\* Used for programmatic data auditing, stripping hidden string anomalies, type coercion, and correlation analysis.

&#x20; \* \*\*Matplotlib \& Seaborn:\*\* Used to generate 300 DPI diagnostic visualizations, including missingness profiles, correlation rankings, cohort boxplots, confusion matrices, ROC/PR curves, and feature attribution charts.

&#x20; \* \*\*Scikit-Learn:\*\* Used for stratified train-test splitting, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, unified `ColumnTransformer` pipelines, `LogisticRegression`, `RandomForestClassifier`, and `StratifiedKFold` cross-validation.

\* \*\*JupyterLab / Jupyter Notebooks:\*\* Used to build, audit, and document the reproducible workflow (`RANDOM\_STATE = 42`).

\* \*\*Git \& GitHub:\*\* Used for version control and project portfolio documentation.



\# Data Preparation and Cleanup



\### Programmatic Sanitization \& Type Coercion



Auditing the raw 400-row dataset uncovered several clinical spreadsheet anomalies: a sequential `id` column (0–249 CKD, 250–399 Not CKD) that would cause index leakage, embedded tab characters (`\\t`) and whitespace fragmenting nominal labels (`ckd\\t`, `\\tyes`, ` yes`), and `?` placeholders causing continuous lab columns (`pcv`, `wc`, `rc`) to be misclassified as text. I sanitized all strings, standardized `?` to `NaN`, dropped `id`, and coerced numerical lab columns to `float64`.



```python

\# Drop sequential ID to prevent index leakage

if "id" in df.columns:

&#x20;   df = df.drop(columns=\["id"])



\# Strip hidden tabs/whitespace and standardize '?' placeholders to NaN

for col in df.select\_dtypes(include=\["object"]).columns:

&#x20;   df\[col] = df\[col].astype(str).str.strip().replace({"?": np.nan, "nan": np.nan, "": np.nan})



\# Coerce misclassified continuous lab columns to float64

for col in \["pcv", "wc", "rc"]:

&#x20;   df\[col] = pd.to\_numeric(df\[col], errors="coerce")

```



\### Stratified Splitting \& Leakage-Free Preprocessing Pipeline



To prevent data leakage, I partitioned the dataset via an \*\*80:20 stratified split\*\* into 320 training patients (200 CKD, 120 Not CKD) and 80 hold-out testing patients (50 CKD, 30 Not CKD). I then encapsulated median imputation and Z-score scaling (for 14 numerical labs) alongside mode imputation and binary one-hot encoding (for 10 categorical risk factors) inside a unified `ColumnTransformer` cloned independently into each model's `Pipeline`.



```python

numeric\_transformer = Pipeline(steps=\[

&#x20;   ("imputer", SimpleImputer(strategy="median")),

&#x20;   ("scaler", StandardScaler())

])



categorical\_transformer = Pipeline(steps=\[

&#x20;   ("imputer", SimpleImputer(strategy="most\_frequent")),

&#x20;   ("onehot", OneHotEncoder(handle\_unknown="ignore", drop="first"))

])



preprocessor = ColumnTransformer(

&#x20;   transformers=\[

&#x20;       ("num", numeric\_transformer, numerical\_cols),

&#x20;       ("cat", categorical\_transformer, categorical\_cols)

&#x20;   ]

)

```



\# The Analysis



View my complete Jupyter Notebook with full code and outputs here: \[Predicting\_Kidney\_Disease.ipynb](files/Predicting\_Kidney\_Disease.ipynb).



\### 1. Target Class Distribution and Missing Data Profile



Before modeling, I audited the binary class distribution and quantified missing laboratory reporting across all 24 predictive clinical attributes.



\#### Results



!\[Clinical Target Distribution and Missing Data Profile](files/images/01\_target\_and\_missingness.png)

\*Target class breakdown (250 CKD vs. 150 Not CKD) alongside missing-value percentages across all 24 clinical features.\*



\#### Insights



\* \*\*Moderate Clinical Class Balance:\*\* The cohort contains \*\*62.5% CKD-positive patients (250)\*\* and \*\*37.5% healthy controls (150)\*\*, motivating stratified sampling and precision-recall evaluation alongside accuracy.

\* \*\*Non-Uniform Laboratory Missingness:\*\* Microscopic urine Red Blood Cells (`38.0%`), Red Blood Cell Count (`32.8%`), White Blood Cell Count (`26.5%`), Potassium (`22.0%`), and Sodium (`21.8%`) had substantial missingness, whereas core renal labs (`sc` at `4.2%`, `bu` at `4.8%`) and comorbidities (`< 1%`) were nearly complete—validating median and mode imputation over row deletion.



\---



\### 2. Biomarker Correlations, Cohort Distributions, and Comorbidity Prevalence



Next, I evaluated linear Pearson correlations with CKD status, compared empirical distributions of the top 6 numerical biomarkers across cohorts, and measured CKD prevalence across all 10 binary clinical symptoms and comorbidities.



\#### Results



!\[Numerical Biomarkers Ranked by Correlation](files/images/02\_numerical\_correlation\_ranking.png)

\*Pearson correlation coefficients (r) ranking all 14 numerical biomarkers against CKD status.\*



!\[Distribution of Top 6 Most Predictive Biomarkers](files/images/03\_top6\_biomarker\_boxplots.png)

\*Comparative boxplots illustrating median shifts and dispersion across Not CKD (0) and CKD (1) cohorts.\*



!\[CKD Prevalence Across Clinical Symptoms and Comorbidities](files/images/04\_categorical\_ckd\_prevalence.png)

\*CKD prevalence rates across all 10 categorical risk factors benchmarked against the 62.5% cohort baseline.\*



\#### Insights



\* \*\*Hematological \& Concentration Markers Lead Inverse Correlations:\*\* \*\*Hemoglobin\*\* ($r = -0.77$), \*\*Packed Cell Volume\*\* ($r = -0.74$), \*\*Specific Gravity\*\* ($r = -0.73$), and \*\*Red Blood Cell Count\*\* ($r = -0.70$) showed strong negative correlations with CKD, reflecting impaired erythropoietin production and reduced tubular urine-concentrating ability.

\* \*\*Proteinuria \& Comorbidity Stratification:\*\* \*\*Urine Albumin\*\* ($r = +0.63$) showed the strongest positive correlation, while abnormal urine findings (`rbc`, `pc`) and systemic comorbidities (`htn`, `dm`, `pe`, `ane`) exhibited \*\*100.0% CKD prevalence\*\* within this cohort.



\---



\### 3. Model Validation and Hold-Out Test Performance



Both encapsulated pipelines were validated via \*\*Stratified Five-Fold Cross-Validation\*\* on the 320-patient training set before final evaluation on the unseen 80-patient hold-out testing set.



\#### Five-Fold Stratified Cross-Validation Results (Training Set, n = 320)



| Evaluation Metric | Logistic Regression | Random Forest |

| :--- | :---: | :---: |

| \*\*Accuracy\*\* | 0.9906 ± 0.0125 | 0.9906 ± 0.0125 |

| \*\*Precision\*\* | 0.9905 ± 0.0190 | 0.9856 ± 0.0191 |

| \*\*Recall\*\* | 0.9950 ± 0.0100 | \*\*1.0000 ± 0.0000\*\* |

| \*\*F1-Score\*\* | 0.9926 ± 0.0098 | \*\*0.9927 ± 0.0098\*\* |

| \*\*ROC-AUC\*\* | \*\*0.9998 ± 0.0004\*\* | 0.9990 ± 0.0013 |

| \*\*PR-AUC\*\* | \*\*0.9999 ± 0.0002\*\* | 0.9994 ± 0.0008 |



\#### Hold-Out Test Set Performance (Unseen Cohort, n = 80)



| Evaluation Metric | Logistic Regression | Random Forest |

| :--- | :---: | :---: |

| \*\*Accuracy (%)\*\* | 98.75 | \*\*100.00\*\* |

| \*\*Precision (%)\*\* | 100.00 | \*\*100.00\*\* |

| \*\*Recall (%)\*\* | 98.00 | \*\*100.00\*\* |

| \*\*F1-Score (%)\*\* | 98.99 | \*\*100.00\*\* |

| \*\*ROC-AUC\*\* | 1.0000 | \*\*1.0000\*\* |

| \*\*PR-AUC\*\* | 1.0000 | \*\*1.0000\*\* |



\#### Results



!\[Model Evaluation Diagnostics](files/images/05\_model\_evaluation\_diagnostics.png)

\*Hold-out test set Confusion Matrices, ROC Curves (AUC = 1.00), and Precision-Recall Curves (AP = 1.00).\*



\#### Insights



\* \*\*Random Forest Eliminates False Negatives:\*\* On the 80-patient test set, Logistic Regression achieved \*\*98.75% accuracy\*\* (misclassifying 1 of 50 CKD cases), whereas Random Forest achieved \*\*100.00% across all metrics\*\* (50 True Positives, 30 True Negatives, 0 False Negatives)—capturing non-linear physiological thresholds across interacting biomarkers.

\* \*\*Perfect Probability Calibration Across Thresholds:\*\* Both classifiers attained \*\*1.0000 ROC-AUC\*\* and \*\*1.0000 PR-AUC\*\*, confirming clean separation of positive and negative clinical profiles.



\---



\### 4. Model Explainability and Feature Attribution



To ensure clinical transparency, I compared Random Forest Gini feature importances against standardized Logistic Regression log-odds coefficients.



\#### Results



Side-by-side comparison of Random Forest Gini importance (left) and Logistic Regression standardized log-odds weights (right).



\#### Top 10 Clinical Predictors Comparison



| Clinical Feature | RF Gini Importance | LR Standardized Coefficient |

| :--- | :---: | :---: |

| \*\*Hemoglobin (g/dL)\*\* | 0.2187 | -1.7338 |

| \*\*Packed Cell Volume (%)\*\* | 0.1712 | -1.3694 |

| \*\*Serum Creatinine (mg/dL)\*\* | 0.1175 | +0.9457 |

| \*\*Red Blood Cell Count\*\* | 0.1154 | -0.9065 |

| \*\*Specific Gravity\*\* | 0.1134 | -1.7052 |

| \*\*Hypertension (yes)\*\* | 0.0566 | +1.2508 |

| \*\*Albumin\*\* | 0.0494 | +1.2166 |

| \*\*Diabetes Mellitus (yes)\*\* | 0.0335 | +1.1774 |

| \*\*Blood Glucose Random (mg/dL)\*\* | 0.0249 | +0.7122 |

| \*\*Blood Urea (mg/dL)\*\* | 0.0215 | +0.4763 |



\#### Insights



• Strong Clinical Convergence: Hemoglobin ranked #1 in both Random Forest (0.2187) and Logistic Regression (-1.7338), with the top five hematological and renal concentration markers (hemo, pcv, sc, rc, sg) driving 73.62% of Random Forest's total impurity reduction.

• Non-Linear Outlier Handling in Trees: Although Serum Creatinine had a moderate linear correlation ($r = +0.30$) due to extreme skewed outliers (up to 76.0 mg/dL), Random Forest ranked it 3rd overall because decision tree splits isolate clinical thresholds without outlier distortion.



\---



\# What I Learned



• Preventing Subtle Data Leakage: Discovered why auditing index ordering (id 0–249 vs. 250–399) and cloning ColumnTransformer pipelines inside cross\_validate are essential for unbiased medical model evaluation.

• Clinical Data Sanitization: Gained practical experience cleaning messy hospital spreadsheet exports containing hidden tab characters, whitespace-fragmented categories, and ? missing-value tokens.

• Linear vs. Tree Decision Mechanisms: Observed how tree ensembles capture non-linear clinical threshold interactions on skewed biomarkers while linear models offer directional log-odds transparency.



\# Insights



• Multi-Biomarker Screening Power: Combining routine hematological markers (Hemoglobin, PCV, RBC) with urinalysis (Specific Gravity, Albumin) and renal clearance labs (Serum Creatinine) enables highly accurate early CKD risk stratification.

• Sensitivity First in Clinical Screening: Evaluating models via Recall and PR-AUC alongside confusion matrices ensures missed positive diagnoses are minimized.



\# Challenges I Faced



• Misclassified Numerical Columns: Identifying that pcv, wc, and rc were stored as text strings due to embedded \\t? tokens required thorough programmatic inspection prior to imputation.

• Interpreting Near-Perfect Benchmark Results: Contextualizing Random Forest's 100% hold-out performance within the 400-patient UCI cohort while recognizing the necessity of external multi-center validation before clinical deployment.



\# Conclusion



This project demonstrates that pairing a leak-free Scikit-Learn preprocessing pipeline with Random Forest (100.00% hold-out Accuracy/Recall, 1.0000 ROC-AUC) and Logistic Regression (98.75% Accuracy, 1.0000 ROC-AUC) provides a transparent, reproducible framework for early Chronic Kidney Disease screening. Future iterations could validate these pipelines on larger, multi-center clinical cohorts, extend binary screening to multiclass CKD severity staging (Stages 1–5), and incorporate SHAP value explanations for patient-level clinical decision support.

