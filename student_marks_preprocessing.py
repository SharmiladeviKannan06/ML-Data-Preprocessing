# ML - Data Preprocessing
# Dataset: student_performance.csv

# STEP 1: Import Libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# STEP 2: Load Dataset
df = pd.read_csv("../student_performance/student_performance.csv")
print("Shape:", df.shape)
print(df.head())

# STEP 3: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 4: Handle Missing Values
imputer = SimpleImputer(strategy='mean')
# Only numeric columns ku mean fill pannrom
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

# STEP 5: Encode Categorical Values
# Object columns iruntha Label Encoding pannrom
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

print("\nAfter Encoding:")
print(df.head())

# STEP 6: Split Features (X) and Target (y)
# Last column ah target nu eduthukrom
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Train - Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nX_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

# STEP 7: Feature Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nPreprocessing Completed Successfully!")
print("X_train first row:", X_train[0])