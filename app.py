from flask import Flask, render_template, request
import pickle
import re

print("APP STARTED")
app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text

@app.route('/test')
def test():
    return "Working"
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    text = request.form['tweet']
    cleaned = clean_text(text)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    result = "Disaster 🚨" if prediction == 1 else "Not Disaster ❌"

    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)

