from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load your trained pickle model
with open("logistic_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=['POST'])
def predict():
    # Get values from form
    cgpa = float(request.form['cgpa'])
    backend = float(request.form['backend'])
    frontend = float(request.form['frontend'])
    project = float(request.form['project'])

    # Convert to numpy array (shape: 1 row, N columns)
    features = np.array([[cgpa, backend, frontend, project]])

    # Make prediction
    prediction = model.predict(features)[0]

    # Decode result (0 or 1)
    result = "Placed" if prediction == 1 else "Not Placed"

    return render_template("index.html", prediction_text=f"Prediction: {result}")

if __name__ == "__main__":
    app.run(debug=True)
