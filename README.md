# Medical Cost Prediction using Regression Models

This project implements and compares multiple regression techniques to predict **medical insurance costs** based on personal attributes using the **Medical Cost Personal Dataset** from Kaggle.

The goal is to understand how different regression models perform on real-world healthcare cost data.

---

## 📊 Models Implemented

1. **Simple Linear Regression**
   - Predicts medical charges using a single feature: `age`

2. **Multiple Linear Regression (MLR)**
   - Uses multiple numerical and categorical features
   - Categorical variables are handled using **One-Hot Encoding**

3. **Polynomial Regression**
   - Captures non-linear relationships between `age` and `charges`
   - Polynomial degree = 2

---

## 🧠 Dataset Features

- `age`: Age of the individual  
- `sex`: Gender  
- `bmi`: Body Mass Index  
- `children`: Number of dependents  
- `smoker`: Smoking status  
- `region`: Residential region  
- `charges`: Medical insurance cost (target variable)

---

## ⚙️ Technologies Used

- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn

---

## 🚀 How to Run the Project

### 1. Clone the repository
```bash
git clone https://github.com/your-username/MedicalCostRegression.git
cd MedicalCostRegression
