from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load saved model
model = joblib.load("bike_demand_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    hour = int(request.form["hour"])
    temperature = float(request.form["temperature"])
    humidity = float(request.form["humidity"])

    input_data = np.array([[hour, temperature, humidity]])
    prediction = model.predict(input_data)

    return render_template(
        "index.html",
        prediction_text=f"Predicted Bike Count: {int(prediction[0])}"
    )

if __name__ == "__main__":
    app.run(debug=True)
