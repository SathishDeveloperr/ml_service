
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from joblib import dump
import os

np.random.seed(42)
n = 500
X = pd.DataFrame({
    'age': np.random.randint(29, 77, size=n),
    'gender': np.random.randint(0,2,size=n),
    'cp': np.random.randint(0,4,size=n),
    'trestbps': np.random.randint(94,200,size=n),
    'chol': np.random.randint(126,564,size=n),
    'fbs': np.random.randint(0,2,size=n),
    'restecg': np.random.randint(0,3,size=n),
    'thalach': np.random.randint(71,202,size=n),
    'exang': np.random.randint(0,2,size=n),
    'oldpeak': np.round(np.random.uniform(0.0,6.2,size=n),1),
    'slope': np.random.randint(0,3,size=n)
})
y = ((X['age']>55).astype(int) + (X['cp']>1).astype(int) + (X['chol']>240).astype(int)) >= 2
y = y.astype(int)

pipeline = Pipeline([('scaler', StandardScaler()), ('clf', RandomForestClassifier(n_estimators=100, random_state=42))])
pipeline.fit(X, y)
os.makedirs('model', exist_ok=True)
dump(pipeline, 'model/model.pkl')
