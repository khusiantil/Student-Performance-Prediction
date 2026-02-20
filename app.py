from flask import Flask, render_template, request
import pickle
import numpy as np
from werkzeug.middleware.proxy_fix import ProxyFix
import os

app = Flask(__name__)

app.wsgi_app = ProxyFix(app.wsgi_app)

model = pickle.load(open("student_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    hours = float(request.form["hours"])
    sleep = float(request.form["sleep"])
    scores = float(request.form["scores"])
    activities = float(request.form["activities"])
    papers = float(request.form["papers"])

    data = np.array([[hours, sleep, scores, activities, papers]])

    prediction = model.predict(data)

    output = round(prediction[0], 2)

    return render_template("index.html", prediction_text="Performance Index is " + str(output))


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)), debug=True)