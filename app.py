from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'model'
KMEANS_PATH = MODEL_DIR / 'kmeans.pkl'
SCALER_PATH = MODEL_DIR / 'scaler.pkl'

kmeans = None
scaler = None
model_ready = False

# Mapping based on your interpretation from stat_penguins
# 0 -> Chinstrap, 1 -> Gentoo, 2 -> Adelie
species_map = {
    0: "Chinstrap",
    1: "Gentoo",
    2: "Adelie"
}


def load_artifacts() -> None:
    global kmeans, scaler, model_ready
    if KMEANS_PATH.exists() and SCALER_PATH.exists():
        with open(KMEANS_PATH, 'rb') as f:
            kmeans = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        model_ready = True
    else:
        model_ready = False


load_artifacts()


@app.route('/')
def home():
    return render_template('index.html', model_ready=model_ready)


@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_ready': model_ready,
        'kmeans_found': KMEANS_PATH.exists(),
        'scaler_found': SCALER_PATH.exists()
    })


@app.route('/predict', methods=['POST'])
def predict():
    if not model_ready:
        return jsonify({
            'error': (
                'Model files not found. Please add kmeans.pkl and scaler.pkl to the model/ folder.'
            )
        }), 500

    try:
        data = request.get_json(force=True)

        culmen_length = float(data['culmen_length_mm'])
        culmen_depth = float(data['culmen_depth_mm'])
        flipper_length = float(data['flipper_length_mm'])
        body_mass = float(data['body_mass_g'])
        sex = int(data['sex'])

        feature_names = [
            'culmen_length_mm',
            'culmen_depth_mm',
            'flipper_length_mm',
            'body_mass_g',
            'sex'
        ]

        values = np.array([[culmen_length, culmen_depth, flipper_length, body_mass, sex]])

        # Use DataFrame-like feature name compatibility when possible
        try:
            import pandas as pd
            input_df = pd.DataFrame(values, columns=feature_names)
            scaled = scaler.transform(input_df)
        except Exception:
            scaled = scaler.transform(values)

        cluster = int(kmeans.predict(scaled)[0])
        species = species_map.get(cluster, 'Unknown')

        species_descriptions = {
            'Adelie': 'Smaller body mass and shorter flippers.',
            'Chinstrap': 'Medium-sized penguins with balanced measurements.',
            'Gentoo': 'Heavier penguins with longer flippers and larger body size.'
        }

        return jsonify({
            'cluster': cluster,
            'species': species,
            'description': species_descriptions.get(species, 'No description available.'),
            'input': {
                'culmen_length_mm': culmen_length,
                'culmen_depth_mm': culmen_depth,
                'flipper_length_mm': flipper_length,
                'body_mass_g': body_mass,
                'sex': 'Male' if sex == 1 else 'Female'
            }
        })

    except KeyError as e:
        return jsonify({'error': f'Missing field: {str(e)}'}), 400
    except ValueError:
        return jsonify({'error': 'Please enter valid numeric values.'}), 400
    except Exception as e:
        return jsonify({'error': f'Unexpected error: {str(e)}'}), 400


if __name__ == '__main__':
    app.run(debug=True)
