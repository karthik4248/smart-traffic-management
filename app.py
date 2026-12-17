import os, uuid
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from classifier import WasteClassifier

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE, "static", "uploads")
os.makedirs(UPLOADS, exist_ok=True)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
classifier = WasteClassifier(os.path.join(BASE, "models", "waste_model.keras"))

def allowed(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in {"png", "jpg", "jpeg", "webp"}

@app.route("/", methods=["GET", "POST"])
def index():
    result = image_url = error = None
    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            error = "Please choose an image."
        elif not allowed(file.filename):
            error = "Upload a PNG, JPG, JPEG or WEBP image."
        else:
            name = uuid.uuid4().hex + "_" + secure_filename(file.filename)
            path = os.path.join(UPLOADS, name)
            file.save(path)
            try:
                result = classifier.predict(path)
                image_url = "uploads/" + name
            except Exception as exc:
                error = str(exc)
                os.remove(path)
    return render_template("index.html", result=result, image_url=image_url, error=error)

@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", error="Image too large. Maximum size is 8 MB."), 413

if __name__ == "__main__":
    app.run(debug=True)
