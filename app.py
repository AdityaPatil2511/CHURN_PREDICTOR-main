from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model, model_columns = pickle.load(open("churn_model.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    user_input = request.form.to_dict()
    customer_id = user_input.pop("customerID")

    df_input = pd.DataFrame([user_input])
    df_input = pd.get_dummies(df_input)

    for col in model_columns:
        if col not in df_input.columns:
            df_input[col] = 0
    df_input = df_input[model_columns]

    prediction = model.predict(df_input)[0]
    result = "Churn" if prediction == 1 else "Not Churn"

    return render_template("result.html", prediction=result, customer_id=customer_id)

if __name__ == '__main__':
    app.run(debug=True)
