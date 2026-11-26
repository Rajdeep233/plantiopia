# 🌿 Plantopia – Online Plant Store with AI Disease Detection

Plantopia is a personal online plant store and plant-care website. Users can browse and buy plants, read care tips,
and use the **Plant Doctor** to detect plant diseases from a photo (camera or upload) and get cure suggestions.

## Features
- 🛍️ Plant store with search, category filter and shopping cart
- 📷 Disease detection from camera capture or uploaded image
- 💊 Cure, symptoms and prevention tips for each detected disease
- 🧠 CNN (MobileNetV2 transfer learning) training script included
- 📱 Responsive design

## Tech Stack
HTML, CSS, JavaScript, Python, Flask, OpenCV, TensorFlow/Keras (CNN)

## Project Structure
```
plantopia/
├── app.py              # Flask backend (API + model inference)
├── train.py            # Train the CNN on PlantVillage dataset
├── data/
│   ├── plants.json     # Plant catalogue
│   └── diseases.json   # Disease info + cures
├── model/              # Trained model is saved here
├── static/             # CSS + JavaScript
├── templates/index.html
└── requirements.txt
```

## Run Locally
```bash
git clone https://github.com/Rajdeep233/plantopia.git
cd plantopia
python -m venv venv
venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## Train the AI model (for real predictions)
1. Download the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) and put the class folders inside `dataset/`.
2. `pip install tensorflow`
3. `python train.py`

This creates `model/plant_disease_model.keras` and `model/class_names.json`. `app.py` loads them automatically.
Without a trained model the app runs in **demo mode** (simple colour-based estimate).

## Author
Rajdeep Pradhan – [GitHub](https://github.com/Rajdeep233)
