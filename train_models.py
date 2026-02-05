import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression , LogisticRegression 
from sklearn.metrics import mean_squared_error, accuracy_score 
from sklearn.pipeline import Pipeline 
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

df= pd.read_csv('/home/ebeanski/Downloads/StudentPerformance.csv')

#preprocessing
df.dropna(inplace=True)
le = LabelEncoder()
for column in df.select_dtypes(include=['object']).columns:
    df[column] = le.fit_transform(df[column])
    X = df.drop('Previous Scores', axis=1)
    y = df['Previous Scores']

print("X shape:", X.shape)
print("y shape:", y.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

#regression model
regressor = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor(n_estimators=100, random_state=42))
])

regressor.fit(X_train, y_train)
y_pred_reg = regressor.predict(X_test)

mse = mean_squared_error(y_test, y_pred_reg)
print(f'Mean Squared Error: {mse}')
print(f'Predictions: {y_pred_reg}')
print(f'Actual:{y_test.values}')
print(f'Feature Importances: {regressor.named_steps["model"].feature_importances_}')


