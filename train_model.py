import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import pickle

# Load dataset
df = pd.read_csv("diabetes.csv")

# Replace 0 with NaN
cols = ['Glucose','BloodPressure','BMI','Insulin','SkinThickness']
df[cols] = df[cols].replace(0, np.nan)

# Fill missing values
df.fillna(df.mean(), inplace=True)

# Split
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Scale
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train model
model = SVC(kernel='rbf', probability=True)
model.fit(X, y)

# Save model + scaler
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("Model saved successfully!")