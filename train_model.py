import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib


class TrainModel:
    def __init__(self, file_path):
        self.file_path = file_path

    def train(self):
        try:
            #load dataset
            data = (
                pd.read_csv(self.file_path))
            print(data.head())
            #feature(input)

            X = data[['Hours Studied', 'Previous Scores']]
            #Target (output)

            Y = data[['Performance Index']]
            #split data
            X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
            #Train model
            model = LinearRegression()
            model.fit(X_train, y_train)

            # test model
            prediction = model.predict(X_test)
            score = r2_score(y_test, prediction)
            print("model accuracy: ", score)

            #save model
            joblib.dump(model, "model.pkl")

            print("model Saved successfully!")
        except Exception as e:

            print("error:", e)


trainer = TrainModel("Student_Performance.csv")
trainer.train()
