import utils 
import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report

def load_data(file_path:str) -> pd.DataFrame:
    "/home/ebeanski/Downloads/StudentPerformance.csv"
    df = pd.read_csv(file_path)
    return df 

def split_data(df:pd.DataFrame, TARGET:str, test_size:float=0.2, random_state:int=42):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train,X_test, y_train, y_test 

def evaluate_regression_model(model, X_test:pd.DataFrame, y_test:pd.Series):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print(f'Mean Squared Error: {mse}')
    print(f'Predictions: {y_pred}')
    print(f'Actual:{y_test.values}')
    