import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------
# 1. Load Dataset
# ----------------------------
df = pd.read_csv("CarPrice_Assignment.csv")

print("\n=== DATA INFO ===")
print(df.info())
print(df.head())

# ----------------------------
# 2. Cleaning
# ----------------------------
if "car_ID" in df.columns:
    df.drop(columns=["car_ID"], inplace=True)

if "CarName" in df.columns:
    df.drop(columns=["CarName"], inplace=True)

# Fill missing values
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# ----------------------------
# 3. EDA (SHOW + SAVE)
# ----------------------------

# Price distribution
plt.figure()
sns.histplot(df["price"], kde=True)
plt.title("Car Price Distribution")
plt.savefig("price_distribution.png")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("correlation.png")
plt.show()

# Engine size vs price
plt.figure()
sns.scatterplot(x="enginesize", y="price", data=df)
plt.title("Engine Size vs Price")
plt.savefig("engine_vs_price.png")
plt.show()

# ----------------------------
# 4. Encoding
# ----------------------------
df = pd.get_dummies(df, drop_first=True)
df = df.dropna()

# ----------------------------
# 5. Split Data
# ----------------------------
X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# 6. Model
# ----------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------------------
# 7. Prediction
# ----------------------------
y_pred = model.predict(X_test)

# ----------------------------
# 8. Evaluation
# ----------------------------
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n=== MODEL PERFORMANCE ===")
print(f"RMSE: {rmse:.2f}")
print(f"R2  : {r2:.2f}")

with open("results.txt", "w") as f:
    f.write(f"RMSE: {rmse:.2f}\n")
    f.write(f"R2  : {r2:.2f}\n")

# ----------------------------
# 9. Visualization (SHOW + SAVE)
# ----------------------------

# Actual vs Predicted
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted")
plt.savefig("actual_vs_predicted.png")
plt.show()

# Residuals
residuals = y_test - y_pred

plt.figure()
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.savefig("residuals.png")
plt.show()

# ----------------------------
# 10. Feature Importance
# ----------------------------
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_
}).sort_values(by="Coefficient", ascending=False).reset_index(drop=True)

print("\nTop Features Influencing Price:")
print(coef_df.head(10))

# Plot top features
top_features = coef_df.head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=top_features, x="Coefficient", y="Feature")
plt.title("Top Features Influencing Car Price")
plt.tight_layout()
plt.savefig("top_features.png")
plt.show()

# ----------------------------
# 11. Conclusions
# ----------------------------
with open("conclusions.txt", "w") as f:
    f.write("=== KEY FINDINGS & CONCLUSIONS ===\n\n")

    f.write("Top Factors Increasing Price:\n")
    for _, row in coef_df.head(5).iterrows():
        f.write(f"- {row['Feature']} (impact: {row['Coefficient']:.2f})\n")

    f.write("\nTop Factors Decreasing Price:\n")
    for _, row in coef_df.tail(5).iterrows():
        f.write(f"- {row['Feature']} (impact: {row['Coefficient']:.2f})\n")

    f.write("\nModel Performance:\n")
    f.write(f"- RMSE: {rmse:.2f}\n")
    f.write(f"- R²: {r2:.2f}\n")

    if r2 > 0.8:
        f.write("- Model performs very well.\n")
    elif r2 > 0.6:
        f.write("- Model performs moderately well.\n")
    else:
        f.write("- Model performance is weak.\n")

    f.write("\nBusiness Insights:\n")
    f.write("- Engine size and horsepower strongly influence price.\n")
    f.write("- High-performance cars are more expensive.\n")

print("\n✅ Project completed. Plots displayed and saved.")