
<div align="center">

# 🚀 Kickstarter Success Predictor

### Predicting Crowdfunding Campaign Outcomes with Machine Learning

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=36BCF7&center=true&vCenter=true&width=650&lines=Machine+Learning+%7C+Predictive+Analytics;Random+Forest+%7C+Extra+Trees;Interactive+Streamlit+Dashboard;Turning+Data+into+Insights" />

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-orange?logo=scikitlearn)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red?logo=streamlit)
![Pandas](https://img.shields.io/badge/Pandas-Data_Processing-150458?logo=pandas)
![Status](https://img.shields.io/badge/Status-Completed-success)

</div>

---

## 📌 About The Project

**Kickstarter Success Predictor** is an end-to-end Machine Learning application that predicts whether a crowdfunding campaign is likely to succeed or fail.

The project uses historical Kickstarter campaign data to identify patterns between campaign characteristics and their outcomes.

Users can enter campaign details, generate predictions, compare campaigns, analyze multiple campaigns through CSV uploads, and explore model performance through an interactive Streamlit dashboard.

## ✨ Features

- 🎯 **Campaign Prediction:** Predict the likelihood of campaign success.
- 📂 **Batch Prediction:** Upload CSV files to predict multiple campaigns.
- ⚖️ **Campaign Comparison:** Compare two campaigns based on their predicted success probabilities.
- 📊 **Category Analytics:** Explore historical success rates across campaign categories.
- 🧠 **Model Insights:** Analyze feature importance and model evaluation metrics.
- 📥 **CSV Export:** Download prediction results.
- ⚙️ **Automated Model Selection:** Compare Random Forest and Extra Trees using cross-validation.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas & NumPy | Data Processing |
| Scikit-learn | Machine Learning |
| Random Forest | Classification |
| Extra Trees | Classification |
| Plotly | Data Visualization |
| Streamlit | Interactive Web Application |
| Joblib | Model Serialization |

## 🧠 Machine Learning Workflow

```text
Dataset
   |
   v
Data Preprocessing
   |
   v
Feature Engineering
   |
   v
Train-Test Split
   |
   v
Cross Validation
   |
   v
Model Comparison
   |
   +------------------+
   |                  |
   v                  v
Random Forest     Extra Trees
   |                  |
   +------------------+
            |
            v
      Model Selection
            |
            v
      Model Evaluation
            |
            v
       Model Saving
            |
            v
    Streamlit Dashboard
            |
            v
    Campaign Prediction
```

## 📊 Features Used

The model uses the following campaign attributes:

| Feature | Description |
|---|---|
| Goal | Target funding amount |
| Duration | Number of campaign days |
| Launch Month | Campaign launch month |
| Launch Day | Day of the week |
| Title Length | Number of characters in the title |
| Title Words | Number of words in the title |
| Category | Campaign category |
| Country | Campaign country |

**Note:** Pledged amount and number of backers are excluded to prevent target leakage because they are outcome-related information.

## 🤖 Machine Learning Models

Two ensemble learning algorithms are evaluated:

**1. Random Forest Classifier**
- Uses multiple decision trees.
- Captures nonlinear relationships.
- Supports class weighting.

**2. Extra Trees Classifier**
- Uses randomized decision-tree splits.
- Builds an ensemble of trees.
- Provides an alternative classification approach.

The model with the higher mean cross-validation ROC-AUC is selected for final training.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Classification Report

## 📁 Project Structure

```text
kickstarter-success-predictor/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── model.joblib  # Generated after model training
```

## ⚡ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/kickstarter-success-predictor.git
```

### 2. Navigate to the project directory

```bash
cd kickstarter-success-predictor
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the dataset

Place the original dataset in the location expected by `train.py`.

### 6. Train the model

```bash
python train.py
```

This trains and evaluates the candidate models and generates the `model.joblib` artifact.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📚 Dataset Information

The project uses historical Kickstarter campaign data from 2012–2013.

The dataset contains:

- Campaign Name
- Category and Subcategory
- Country
- Launch Date
- Deadline
- Funding Goal
- Amount Pledged
- Number of Backers
- Campaign State

For binary classification:

- `Successful` → 1
- `Failed` → 0

Canceled and suspended campaigns are excluded.

## ⚠️ Limitations

- The dataset represents historical campaigns from 2012–2013.
- Historical patterns may not reflect current crowdfunding trends.
- Predictions are estimates, not guarantees.
- Model probabilities are not calibrated.
- Performance on recent campaigns requires further validation.

## 🔮 Future Improvements

- [ ] Add time-based model validation.
- [ ] Implement probability calibration.
- [ ] Experiment with XGBoost and LightGBM.
- [ ] Integrate SHAP for model explainability.
- [ ] Use more recent Kickstarter data.
- [ ] Deploy the application online.
- [ ] Implement model monitoring.

## 👨‍💻 Author

**Anurag Dash**

MCA Graduate | Generative AI Specialization

Interested in Machine Learning, Artificial Intelligence, and building practical AI applications.

[GitHub Profile](https://github.com/YOUR_USERNAME)

---

<div align="center">

### ⭐ If you find this project useful, consider giving it a star!

**Built with Python | Machine Learning | Streamlit**

</div>
