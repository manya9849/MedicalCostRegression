# medical_cost_regression.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("data/insurance.csv")
print(df.head())
print(df.describe())

# Preprocessing categorical features
categorical_features = ['sex', 'smoker', 'region']
numerical_features = ['age', 'bmi', 'children']

# encode categorical features
ct = ColumnTransformer([
    ('onehot', OneHotEncoder(drop='first'), categorical_features)
], remainder='passthrough')

X = df[categorical_features + numerical_features]
X = ct.fit_transform(X)
y = df['charges']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# Linear Regression (simple version: only 'age' vs 'charges')
X_simple = df[['age']].values
y_simple = df['charges'].values
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_simple, y_simple, test_size=0.2, random_state=42)

linear_model = LinearRegression()
linear_model.fit(X_train_s, y_train_s)
y_pred_linear = linear_model.predict(X_test_s)
print("Simple Linear Regression R2:", r2_score(y_test_s, y_pred_linear))

plt.scatter(X_simple, y_simple, color='blue')
plt.plot(X_test_s, y_pred_linear, color='red')
plt.title("Linear Regression (Age vs Charges)")
plt.xlabel("Age")
plt.ylabel("Charges")
plt.show()


# Multiple Linear Regression 
mlr_model = LinearRegression()
mlr_model.fit(X_train, y_train)
y_pred_mlr = mlr_model.predict(X_test)
print("Multiple Linear Regression R2:", r2_score(y_test, y_pred_mlr))


# Polynomial Regression (age vs charges, degree=2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_simple)
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_poly, y_simple, test_size=0.2, random_state=42)

poly_model = LinearRegression()
poly_model.fit(X_train_p, y_train_p)
y_pred_poly = poly_model.predict(X_test_p)
print("Polynomial Regression R2:", r2_score(y_test_p, y_pred_poly))

plt.scatter(X_simple, y_simple, color='blue')
plt.scatter(X_test_s, y_pred_poly, color='red')
plt.title("Polynomial Regression (Age vs Charges)")
plt.xlabel("Age")
plt.ylabel("Charges")
plt.show()
