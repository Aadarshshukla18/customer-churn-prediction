# 📊 Customer Churn Prediction

## 🎯 Accuracy Achieved: 90%

This project focuses on predicting whether a customer will leave (churn) or stay with a company using Machine Learning techniques. It includes data analysis, visualization, feature engineering, and model building.

---

## 🚀 Project Overview

Customer churn is a major challenge for businesses. This project helps in:

* Identifying customers likely to leave
* Understanding factors influencing churn
* Building predictive models to improve retention

---

## 📁 Dataset

The dataset contains customer-related information such as:

* Credit Score
* Age
* Tenure
* Balance
* Number of Products
* Estimated Salary
* Gender
* Country
* Active Member Status
* Credit Card Ownership
* Churn (Target Variable)

---

## ⚙️ Technologies Used

* Python 🐍
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

---

## 🔍 Project Workflow

### 1. Data Loading

* Loaded dataset using Pandas
* Checked shape and previewed data

### 2. Data Exploration (EDA)

* Analyzed feature distributions
* Used visualizations:

  * KDE plots
  * Pair plots
  * Violin plots
  * Count plots
  * Heatmaps

### 3. Feature Engineering

* Created new features:

  * Balance per product
  * Salary to balance ratio
* Handled missing and infinite values

### 4. Data Preprocessing

* Encoding categorical variables
* Feature scaling
* Handling missing values using pipelines

### 5. Model Building

* Logistic Regression → Accuracy: **85%**
* Random Forest → Accuracy: **90%**

### 6. Model Evaluation

* Train-test split
* Cross-validation
* Performance metrics evaluation

---

## 📊 Visualizations

* Churn distribution
* Feature relationships
* Correlation heatmap
* Customer behavior insights

---

## 📈 Results

* Logistic Regression Accuracy: **85%**
* Random Forest Accuracy: **90%**

✅ Random Forest performed best and was selected as the final model.

### Key Insights:

* Customers with low balance and inactivity are more likely to churn
* Age plays a significant role
* Number of products affects customer retention

---

## 🛠️ How to Run

1. Clone the repository:

```bash
git clone https://github.com/Aadarshshukla18/customer-churn-prediction.git
```

2. Navigate to the project folder:

```bash
cd customer-churn-prediction
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the notebook:

```bash
jupyter notebook Analysis.ipynb
```

---

## 📦 Requirements

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

---

## 📌 Future Improvements

* Hyperparameter tuning
* Use advanced models (XGBoost, LightGBM)
* Deploy model using Streamlit or Flask
* Real-time prediction system

---

## 🤝 Contributing

Feel free to fork this repository and improve the project.

---

## 📬 Contact

If you have any questions or suggestions, feel free to reach out.

## 👨 Author

##    🎯 Aadarsh shukla (Data Scientist)
---

⭐ If you like this project, don’t forget to give it a star!
