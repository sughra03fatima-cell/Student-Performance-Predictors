import joblib

class Predictor:
    def __init__(self):
        try:
            self.model = joblib.load("model.pkl")
        except Exception as e:
            print("Error loading model:",e)
    def predict_score(self, hours, previous_score):
        try:
            prediction = self.model.predict([hours, previous_score])
            return round (prediction[0], 2)
        except Exception as e:
            return str(e)
