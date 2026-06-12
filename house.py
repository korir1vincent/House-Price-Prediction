# IMPORT LIBRARIES
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler 

sns.set_style("darkgrid")

# LOAD DATA

file_path = r"/home/vincent/Linear_regression/House_prediction/house_prices.csv"

df = pd.read_csv(file_path)

# FILL MISSING VALUES

num_cols = ["size_sqft","bedrooms","bathrooms","floors","age","location_score","price"
]
cat_cols = ["neighborhood"]

df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
df[cat_cols] = df[cat_cols].fillna("unknown")

# ENCODING/ PREPROCESSING

if "neighborhood" in df.columns:
  df = pd.get_dummies(df, columns=["neighborhood"], drop_first=True)

print(df.info())

# SPLIT DATA INTO TRAINING AND TESTING

x = df.drop(["price"], axis=1)
y = df["price"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42) 
# FEATURE SCALING
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

print("\n ===Features (x)===")
print(x.head())

print("\n ===Features (y)===")
print(y.head())

#TRAIN LINEAR REGRESSION
model = LinearRegression()
model.fit(x_train_scaled, y_train)
y_pred = model.predict(x_test_scaled)

#EVALUATE MODEL
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n ===Model Evaluation===")
print(f"Mean squared error = {mse:.2f}")
print(f"R2 Score = {r2:.2f}")

# VISUALIZE PREDICTION

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, edgecolors='k')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel("Actual prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs predicted house prices")
plt.tight_layout()
plt.show()

#FEATURE IMPORTANCE

coefficients = pd.DataFrame(
  {
    "Features" : x.columns,
    "Coefficients" : model.coef_
  }
)

print("\n ===feature coefficients===")
print(coefficients.sort_values(by="Coefficients", ascending=False))