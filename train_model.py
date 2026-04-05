# train_model.py

import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# -------------------------
# 1. Load dataset
# -------------------------
data = pd.read_csv("data/data.csv")   # change to your dataset path

# Example:
# last column = target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# -------------------------
# 2. Train/Test split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 3. Train model
# -------------------------
model = LogisticRegression()
model.fit(X_train, y_train)

# -------------------------
# 4. Save model
# -------------------------
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/model.pkl")

print("✅ Model saved successfully!")