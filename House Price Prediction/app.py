from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__, template_folder='templates', static_folder='static')

with open('house_price_pipeline.pkl', 'rb') as f:
    model = pickle.load(f)

FEATURE_NAMES = [
    'MedInc',
    'HouseAge',
    'AveRooms',
    'AveBedrms',
    'Population',
    'AveOccup',
    'Latitude',
    'Longitude'
]


@app.route('/')
def home():
    return render_template('index.html', feature_names=FEATURE_NAMES)


@app.route('/predict', methods=['POST'])
def predict():
    try:
        values = []
        for name in FEATURE_NAMES:
            values.append(float(request.form[name]))

        features = np.array([values])
        prediction = model.predict(features)[0]

        return render_template(
            'index.html',
            feature_names=FEATURE_NAMES,
            prediction_text=f'Estimated House Value: ${prediction:,.2f}k'
        )
    except Exception as e:
        return render_template(
            'index.html',
            feature_names=FEATURE_NAMES,
            prediction_text=f'Error: {str(e)}'
        )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
