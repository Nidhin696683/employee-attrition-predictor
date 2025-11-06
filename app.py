from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load your trained model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')  # Load the form

@app.route('/predict', methods=['POST'])
def predict():
    # Get form inputs
    age = int(request.form['age'])
    salary = float(request.form['salary'])
    satisfaction = int(request.form['satisfaction'])
    dept = int(request.form['department'])

    # Prepare input for model
    input_data = np.array([[age, salary, satisfaction, dept]])
    prediction = model.predict(input_data)

    result = '🚫 Employee may Leave' if prediction[0] == 1 else '✅ Employee will Stay'
    return render_template('result.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)
