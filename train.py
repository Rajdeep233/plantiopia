"""Train the plant disease CNN (transfer learning with MobileNetV2).

1. Download the PlantVillage dataset (e.g. from Kaggle) and arrange it like:
       dataset/
         Tomato___Early_blight/ img1.jpg ...
         Tomato___Late_blight/  ...
         Tomato___healthy/      ...
2. Install TensorFlow:  pip install tensorflow
3. Run:  python train.py
The model and class list are saved into the model/ folder and app.py loads them automatically.
"""
import json
import tensorflow as tf

DATA_DIR = "dataset"
IMG_SIZE = (224, 224)
BATCH = 32
EPOCHS = 5

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=42, image_size=IMG_SIZE, batch_size=BATCH)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=42, image_size=IMG_SIZE, batch_size=BATCH)
class_names = train_ds.class_names
print("Classes:", class_names)

base = tf.keras.applications.MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = tf.keras.layers.RandomFlip("horizontal")(inputs)
x = tf.keras.layers.RandomRotation(0.1)(x)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

model.save("model/plant_disease_model.keras")
with open("model/class_names.json", "w") as f:
    json.dump(class_names, f)
print("Saved model to model/")
