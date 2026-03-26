import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Load dataset
df = pd.read_csv("medical_Diagnosis_dataset.csv")

# Assume last column is target (change if needed)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train
model = SVC(kernel='rbf', probability=True)
model.fit(X, y)

# Save
pickle.dump(model, open("model_medical.pkl", "wb"))
pickle.dump(scaler, open("scaler_medical.pkl", "wb"))

print("Medical model saved!")