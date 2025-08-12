import numpy as np
from bidict import bidict
from flask import (
    Flask, render_template, request,
    redirect, url_for, session
)
from random import choice
from tensorflow import keras
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

ENCODER = bidict({
    'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6,
    'G': 7, 'H': 8, 'I': 9, 'J': 10, 'K': 11, 'L': 12,
    'M': 13, 'N': 14, 'O': 15, 'P': 16, 'Q': 17, 'R': 18,
    'S': 19, 'T': 20, 'U': 21, 'V': 22, 'W': 23, 'X': 24,
    'Y': 25, 'Z': 26
})


app = Flask(__name__)
app.secret_key = 'alphabet_quiz'

# Load the model once at startup to avoid loading it on each request
try:
    MODEL = keras.models.load_model('letter.h5', compile=False)
    MODEL.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    print("Successfully loaded and compiled model from letter.h5")
except Exception as e:
    print(f"Error loading model: {e}")
    MODEL = None


@app.route('/')
def index():
    session.clear()
    return render_template("index.html")

@app.route('/add-data', methods=['GET'])
def add_data_get():
    message = session.get('message', '')
    
    # labels = np.load('data/labels.npy')
    # count = {k: 0 for k in ENCODER.keys()}
    # for label in labels:
    #     count[label] += 1
    # count = sorted(count.items(), key=lambda x: x[1])
    # letter = count[0][0]

    letter = choice(list(ENCODER.keys()))
    
    return render_template("addData.html", letter=letter, message=message)

@app.route('/add-data', methods=['POST'])
def add_data_post():

    label = request.form['letter']
    labels = np.load('data/labels.npy')
    labels = np.append(labels, label)
    np.save('data/labels.npy', labels)

    pixels = request.form['pixels']
    pixels = pixels.split(',')
    img = np.array(pixels).astype(float).reshape(1, 50, 50)
    imgs = np.load('data/images.npy')
    imgs = np.vstack([imgs, img])
    np.save('data/images.npy', imgs)

    session['message'] = f'"{label}" added to the training dataset'

    return redirect(url_for('add_data_get'))

@app.route('/practice', methods=['GET'])
def practice_get():
    letter = choice(list(ENCODER.keys()))
    return render_template("practice.html", letter=letter, correct='')

@app.route('/practice', methods=['POST'])
def practice_post():
    try:
        letter = request.form['letter']

        pixels = request.form['pixels']
        pixels = pixels.split(',')
        
        # Normalize the input data (scale to 0-1)
        img = np.array(pixels).astype(float)
        # Apply the same preprocessing as during training
        img = img / 255.0
        img = img.reshape(1, 50, 50, 1)

        # Use the pre-loaded model
        if MODEL is not None:
            # Check if it's a TFSMLayer or a regular model
            if isinstance(MODEL, keras.layers.TFSMLayer):
                # TFSMLayer might return a dictionary with predictions
                pred = MODEL(img)
                # Get the actual prediction tensor (adjust key if needed)
                pred_tensor = pred['output'] if isinstance(pred, dict) else pred
                pred_letter = np.argmax(pred_tensor, axis=-1)
            else:
                # Regular model
                predictions = MODEL.predict(img, verbose=0)
                pred_letter = np.argmax(predictions, axis=-1)
            
            # Get the predicted letter
            try:
                pred_letter = ENCODER.inverse[pred_letter[0]]
                print(f"Predicted letter: {pred_letter}, Actual letter: {letter}")
            except KeyError:
                # Handle case where prediction is out of range
                print(f"Prediction out of range: {pred_letter[0]}")
                pred_letter = "?"
        else:
            # Fallback if model couldn't be loaded
            pred_letter = "?"

        correct = 'yes' if pred_letter == letter else 'no'
        letter = choice(list(ENCODER.keys()))

        return render_template("practice.html", letter=letter, correct=correct)

    except Exception as e:
        print(f"Error in prediction: {e}")
        import traceback
        traceback.print_exc()
        return render_template('error.html')


if __name__ == '__main__':
    app.run(debug=True)