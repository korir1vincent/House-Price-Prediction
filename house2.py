import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


sns.set_style("darkgrid")

file_path = r"/home/vincent/Linear_regression/House_prediction/house_prices_2.csv"

df = pd.read_csv(file_path)

num_cols = ["size_sqft","bedrooms","bathrooms","floors","age","location_score","garage_spaces","lot_size","price"
]
cat_cols = ["neighborhood","house_type","condition"]

df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
df[cat_cols] = df[cat_cols].fillna("Unknown")

if "neighborhood" in df.columns and "house_type" in df.columns and "condition" in df.columns:
  df = pd.get_dummies(df, columns=["neighborhood","house_type","condition"], drop_first=True, dtype=int)

print(df.info())

x = df.drop(["price"], axis=1)
y = df["price"]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model = LinearRegression()
model.fit(x_train_scaled, y_train)
y_pred = model.predict(x_test_scaled)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n ===Model Evaluation===")
print(f"Mean squared error: {mse:.2f}")
print(f"r_2 score: {r2:.2f}")

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, edgecolors='k')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel("Actual prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs predicted house prices")
plt.tight_layout()
plt.show()

coefficients = pd.DataFrame({
  "Features" : x.columns,
  "Coefficients" : model.coef_
})

print("\n ===Feature Coefficients===")
print(coefficients.sort_values(by="Coefficients", ascending=False))

 