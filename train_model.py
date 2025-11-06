# ---------- train_model.py ----------
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import pickle

# 1. Create a small dummy dataset (you can replace with real HR data)
data = {
    'Age': [25, 30, 35, 40, 45, 50, 29, 32],
    'Salary': [30000, 40000, 50000, 60000, 70000, 80000, 38000, 42000],
    'JobSatisfaction': [3, 4, 2, 4, 3, 2, 4, 3],
    'Department': [0, 1, 2, 1, 0, 2, 0, 1],   # 0=Sales,1=HR,2=R&D
    'Attrition': [1, 0, 0, 0, 1, 1, 0, 0]     # 1=Leave, 0=Stay
}
df = pd.DataFrame(data)

# 2. Split data
X = df[['Age', 'Salary', 'JobSatisfaction', 'Department']]
y = df['Attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# 4. Save the model
pickle.dump(model, open('model.pkl', 'wb'))
print("✅ Model trained and saved as model.pkl")
