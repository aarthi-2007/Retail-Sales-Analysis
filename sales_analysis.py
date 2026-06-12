import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =====================================
# CREATE OUTPUT FOLDER
# =====================================

os.makedirs("output_images", exist_ok=True)

# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv("sales_data.csv")

print("\n========== DATASET PREVIEW ==========")
print(df.head())

print("\n========== DATASET SHAPE ==========")
print(df.shape)

# =====================================
# DATA CLEANING
# =====================================

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)

print("\nRows after removing duplicates:", len(df))

# =====================================
# DATE CONVERSION
# =====================================

df["OrderDate"] = pd.to_datetime(df["OrderDate"])

df["Year"] = df["OrderDate"].dt.year
df["Month"] = df["OrderDate"].dt.month

# =====================================
# SALES BY CATEGORY
# =====================================

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Category",
    y="Sales"
)

plt.title("Sales by Category")
plt.tight_layout()

plt.savefig("output_images/category_sales.png")

plt.close()

# =====================================
# PROFIT BY REGION
# =====================================

plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Region",
    y="Profit"
)

plt.title("Profit by Region")
plt.tight_layout()

plt.savefig("output_images/profit_region.png")

plt.close()

# =====================================
# MONTHLY SALES TREND
# =====================================

monthly_sales = df.groupby("Month")["Sales"].sum()

plt.figure(figsize=(10, 5))

plt.plot(
    monthly_sales.index,
    monthly_sales.values,
    marker="o"
)

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")

plt.grid(True)

plt.tight_layout()

plt.savefig("output_images/monthly_sales.png")

plt.close()

# =====================================
# CORRELATION HEATMAP
# =====================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    df[["Sales", "Profit", "Quantity", "Discount"]].corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("output_images/heatmap.png")

plt.close()

# =====================================
# MACHINE LEARNING
# =====================================

data = df.copy()

encoder = LabelEncoder()

for col in ["Category", "Region", "Segment"]:
    data[col] = encoder.fit_transform(data[col])

features = [
    "Category",
    "Region",
    "Segment",
    "Quantity",
    "Discount",
    "Month",
    "Year"
]

X = data[features]
y = data["Sales"]

# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================
# MODEL TRAINING
# =====================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# =====================================
# PREDICTIONS
# =====================================

predictions = model.predict(X_test)

# =====================================
# MODEL EVALUATION
# =====================================

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print("MAE :", round(mae, 2))
print("RMSE :", round(rmse, 2))
print("R2 Score :", round(r2, 2))

# =====================================
# SAVE RESULTS
# =====================================

with open("output_images/model_results.txt", "w") as file:
    file.write("Retail Sales Prediction Results\n")
    file.write("---------------------------------\n")
    file.write(f"MAE : {round(mae, 2)}\n")
    file.write(f"RMSE : {round(rmse, 2)}\n")
    file.write(f"R2 Score : {round(r2, 2)}\n")

print("\nGraphs saved successfully!")
print("Check the output_images folder.")