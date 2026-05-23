from flask import Flask, render_template, request
from predictor import Predictor

app = Flask(__name__)

predictor = Predictor()


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    hours = float(request.form['hours'])
    previous_score = float(request.form['previous_score'])

    result = predictor.predict_score(
        hours,
        previous_score
    )

    return render_template(
        'index.html',
        prediction=result
    )


if __name__ == "__main__":
    app.run(debug=True)