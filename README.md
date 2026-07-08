# 📉 Customer Churn Prediction

A complete, end-to-end Machine Learning project that predicts whether a
telecom customer will **churn** (leave the company) based on their account
details, services subscribed, and billing information.

This project demonstrates:
- Data cleaning & preprocessing (handling missing values, encoding, scaling)
- Training and comparing **3 classification algorithms**: Logistic Regression,
  Random Forest, and Gradient Boosting
- **Hyperparameter tuning** using `GridSearchCV` with 5-fold cross-validation
- Model evaluation using Accuracy, Precision, Recall, F1-score, and ROC-AUC
- Saving the trained pipeline with `joblib` for reuse
- A live prediction web app built with **Streamlit**

Everything used is **100% free** — no API keys, no paid services, no logins.
The dataset is downloaded from a public GitHub mirror of IBM's sample Telco
Customer Churn dataset.

---

## 📁 Project Structure

```
customer_churn_prediction/
│
├── data/
│   └── Telco-Customer-Churn.csv       # Raw dataset (7,043 customers)
│
├── models/
│   ├── churn_model.pkl                # Saved trained pipeline (preprocessing + best model)
│   └── model_metadata.json            # Metrics, best params, feature info
│
├── reports/                           # Auto-generated evaluation plots
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── feature_importance.png
│
├── src/
│   ├── preprocessing.py               # Data cleaning & feature-splitting functions
│   ├── train_model.py                 # Trains & tunes 3 models, saves the best one
│   └── evaluate.py                    # Generates evaluation plots
│
├── app.py                             # Streamlit web app for live predictions
├── requirements.txt                   # All Python dependencies
├── .gitignore
└── README.md                          # You are here
```

---

## 🧠 About the Dataset

- **Source:** IBM Telco Customer Churn dataset (public, free, no login required)
- **Rows:** 7,043 customers
- **Target column:** `Churn` (Yes/No)
- **Features:** Demographics (gender, senior citizen, partner, dependents),
  account info (tenure, contract type, payment method), services subscribed
  (phone, internet, streaming, security add-ons), and billing (monthly &
  total charges).

---

## 🤖 Models Trained & Tuned

| Model               | Hyperparameters Tuned                                      |
|----------------------|-------------------------------------------------------------|
| Logistic Regression  | `C`, `penalty`, `solver`                                     |
| Random Forest         | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf` |
| Gradient Boosting     | `n_estimators`, `learning_rate`, `max_depth`                |

All three are tuned using `GridSearchCV` (5-fold CV, scoring = ROC-AUC), and
the **best performing model is automatically selected and saved**.

**Result from our run:** Gradient Boosting won with **Test ROC-AUC ≈ 0.845**
and **Test F1-score ≈ 0.57** on the churn class (this is a naturally
imbalanced problem — only ~26% of customers churn).

---

## 🚀 How to Run This Project (Step-by-Step, from scratch)

These steps assume you have **Python 3.9+** installed. If you're not sure,
open a terminal and type `python3 --version` to check.

### Step 1: Get the project folder
Make sure you have the entire `customer_churn_prediction/` folder on your
computer (with all the files/folders shown in the structure above).

### Step 2: Open a terminal in the project folder
- **Windows:** Open the folder in File Explorer → right-click → "Open in Terminal" (or use `cd` in Command Prompt/PowerShell)
- **Mac/Linux:** Open Terminal and navigate using `cd`

```bash
cd path/to/customer_churn_prediction
```

### Step 3: Create a virtual environment
A virtual environment keeps this project's Python packages separate from
your system Python (best practice, avoids version conflicts).

```bash
python3 -m venv venv
```

### Step 4: Activate the virtual environment

**On Windows (Command Prompt):**
```bash
venv\Scripts\activate
```

**On Windows (PowerShell):**
```bash
venv\Scripts\Activate.ps1
```

**On Mac/Linux:**
```bash
source venv/bin/activate
```

You'll know it worked because your terminal prompt will now show `(venv)`
at the beginning.

### Step 5: Install all required libraries
```bash
pip install -r requirements.txt
```
This installs: pandas, numpy, scikit-learn, joblib, and streamlit. It may
take 1-3 minutes depending on your internet speed.

### Step 6: Train the model
```bash
python src/train_model.py
```
This will:
- Load and clean the dataset
- Run GridSearchCV to tune 3 models (takes ~2 minutes on a normal laptop)
- Print out metrics for each model
- Save the best model to `models/churn_model.pkl`

You should see output ending with `TRAINING COMPLETE!`

### Step 7 (Optional but recommended for resume/GitHub): Generate evaluation plots
```bash
python src/evaluate.py
```
This creates confusion matrix, ROC curve, and feature importance plots
inside the `reports/` folder — great to include as screenshots in your
resume, LinkedIn post, or GitHub README.

### Step 8: Launch the Streamlit web app
```bash
streamlit run app.py
```
This will automatically open a browser tab at `http://localhost:8501`
where you can fill in customer details and get live churn predictions.

### Step 9: Stop the app
Press `Ctrl + C` in the terminal when you're done.

### Step 10 (next time you use the project):
You don't need to reinstall anything or retrain the model unless you change
the code. Just activate the virtual environment and run the app:
```bash
source venv/bin/activate      # or venv\Scripts\activate on Windows
streamlit run app.py
```

---

## 📊 Sample Results

| Metric          | Value  |
|------------------|--------|
| Best Model       | Gradient Boosting |
| Test ROC-AUC     | 0.845  |
| Test Accuracy    | 0.798  |
| Test Precision   | 0.656  |
| Test Recall      | 0.505  |
| Test F1-score    | 0.571  |

*(Exact numbers may vary slightly by ±0.01 depending on your scikit-learn version.)*

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Data handling:** pandas, numpy
- **ML:** scikit-learn (Logistic Regression, Random Forest, Gradient Boosting, GridSearchCV, Pipeline, ColumnTransformer)
- **Visualization:** matplotlib, seaborn
- **Model persistence:** joblib
- **Frontend:** Streamlit
- **Dataset:** IBM Telco Customer Churn (public/free)

---

## 💡 Possible Future Improvements
- Add SHAP values for model explainability
- Try XGBoost/LightGBM for potentially better performance
- Deploy on Streamlit Community Cloud (free hosting) for a live demo link
- Add SMOTE for better handling of class imbalance

---

## 📝 For Your Resume

Suggested resume bullet points:

> - Built and deployed an end-to-end Customer Churn Prediction system using
>   Python and scikit-learn, comparing Logistic Regression, Random Forest,
>   and Gradient Boosting models tuned via GridSearchCV, achieving 0.845
>   ROC-AUC on held-out test data.
> - Engineered a preprocessing pipeline (encoding, scaling) using
>   scikit-learn's Pipeline and ColumnTransformer to ensure consistent
>   train/inference behavior; persisted the trained model with joblib.
> - Developed an interactive Streamlit web application enabling real-time
>   churn probability predictions from user-entered customer data.
