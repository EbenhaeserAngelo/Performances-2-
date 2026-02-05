import streamlit as st 
import pandas as pd
import sklearn as sk
from sklearn.model_selection import train_test_split
from preprocessing import preprocess_data
from utils import load_data, split_data, evaluate_regression_model
from sklearn.ensemble import RandomForestRegressor 
from sklearn.pipeline import Pipeline
from preprocessing import preprocess_data
@st.cache_data 
def get_data(file_path):
    df = load_data(file_path)
    return df
def main():
    st.title("Student Performance Prediction")
    file_path = '/home/ebeanski/Downloads/StudentPerformance.csv'
    df = get_data(file_path)
    st.write("Dataset Preview:")
    st.dataframe(df.head())
    TARGET = 'Previous Scores'
    
    X, y, preprocessor = preprocess_data(df, TARGET)
    X_train, X_test, y_train, y_test = split_data(df, TARGET)
    
    regressor = Pipeline([
        ('preprocessor', preprocessor),
        (('model', RandomForestRegressor(n_estimators=100, random_state=42)))
    ])
    regressor.fit(X_train, y_train)
    st.subheader("Model Evaluation")
    evaluate_regression_model(regressor, X_test, y_test)
    st.subheader("Feature Importances")
    st.write(regressor.named_steps['model'].feature_importances_)
    
    if __name__ == "__main__":
        main()
    st.write("Model training and evalution completed.")






