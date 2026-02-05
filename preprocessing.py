import pandas as pd 
from sklearn.preprocessing import StandardScaler , OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline 

def preprocess_data(df, TARGET_COL):
    X = df.drop(columns=TARGET_COL)
    y = df[TARGET_COL]
    
    num_cols = X.select_dtypes(include="number").columns
    cat_cols = X.select_dtypes(include="object").columns
    
    numeric_pipeline = Pipeline(steps=[
        ('scaler', StandardScaler())])
    
    categorical_pipeline = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
    
    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_pipeline, num_cols),
        ('cat', categorical_pipeline, cat_cols)
    ])
    
    return X, y, preprocessor

