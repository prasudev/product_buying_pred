from flask import Flask, request, render_template
import joblib
import pandas as pd
import os


app = Flask(__name__, template_folder=os.getcwd())


model_path = "purchase_model.pkl"
if not os.path.exists(model_path):
    raise FileNotFoundError("❌ Model file not found. Please run train_model.py first.")

model = joblib.load(model_path)


@app.route('/')
def home():
    return render_template('prediction.html')  # Make sure this HTML is in the same folder


@app.route('/predict', methods=['POST'])
def predict():
    try:
      
        age = int(request.form['age'])
        gender = 1 if request.form['gender'] == 'Male' else 0
        product_views = int(request.form['product_views'])
        discount = 1 if request.form['discount'] == 'Yes' else 0

   
        input_data = pd.DataFrame([[age, gender, product_views, discount]],
                                  columns=['age', 'gender', 'product_views', 'discount'])

     
        prediction = model.predict(input_data)[0]
        result = "✅ Customer is Likely to Purchase" if prediction == 1 else "❌ Customer is Not Likely to Purchase"

        return render_template('prediction.html', result=result)

    except Exception as e:
     
        return render_template('prediction.html', result=f"⚠️ Error: {str(e)}")


if __name__ == '__main__':
    app.run(debug=True, port=8000)

