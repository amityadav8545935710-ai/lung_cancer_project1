from flask import Flask, render_template, request
import tensorflow as tf
import cv2
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("model/model.h5")

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = img.reshape(1, 224, 224, 3)

    result = model.predict(img)[0][0]
    confidence = round(result * 100, 2)

    if result > 0.5:
        if result > 0.8:
            stage = "Possible Stage 3-4"
        elif result > 0.6:
            stage = "Possible Stage 2"
        else:
            stage = "Possible Stage 1"

        return f"Cancer Detected 😢 ({confidence}%) - {stage}"
    else:
        return f"Normal ✅ ({round(100 - confidence, 2)}%)"

# Highlight suspicious area
def highlight_area(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (224, 224))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (21, 21), 0)

    _, _, _, maxLoc = cv2.minMaxLoc(blur)

    output = img.copy()
    cv2.circle(output, maxLoc, 40, (0, 0, 255), 3)

    output_path = "static/output.png"
    cv2.imwrite(output_path, output)

    return output_path

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        name = request.form.get('name')
        file = request.files.get('file')

        if not file or file.filename == '':
            return render_template('index.html', result="No file selected ❌")

        filepath = os.path.join("uploads", file.filename)
        file.save(filepath)

        result = predict_image(filepath)
        highlighted = highlight_area(filepath)

        date = datetime.now().strftime("%d-%m-%Y %H:%M")

        return render_template(
            'index.html',
            result=result,
            name=name,
            date=date,
            image=highlighted
        )

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)