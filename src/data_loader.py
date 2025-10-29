# Data loading and scaling module

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def Load_data(file_path=None):
    if file_path:
        df = pd.read_csv(file_path)
        df = df.drop(columns=['Id'], errors='ignore')
        X = df.drop(columns=['Species'], errors='ignore')
        y = df['Species']

        le = LabelEncoder()
        y = le.fit_transform(y)
    else:
        iris = load_iris()
        X, y = iris.data, iris.target

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return train_test_split(X_scaled, y, test_size=0.2, random_state=42)
