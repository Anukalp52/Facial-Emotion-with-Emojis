import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Paths
train_dir = "C:/Users/anuka/OneDrive/Desktop/facial emotion/archive (1)/train"
val_dir = "C:/Users/anuka/OneDrive/Desktop/facial emotion/archive (1)/test"

# Data Generators
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir, target_size=(48, 48), batch_size=64, color_mode="grayscale", class_mode='categorical'
)
val_data = val_datagen.flow_from_directory(
    val_dir, target_size=(48, 48), batch_size=64, color_mode="grayscale", class_mode='categorical'
)

# Model
model = models.Sequential([
    layers.Conv2D(64, (3,3), activation='relu', input_shape=(48, 48, 1)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(7, activation='softmax')  # 7 emotions
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit(train_data, validation_data=val_data, epochs=15)

# Save directory
if not os.path.exists("saved_models"):
    os.makedirs("saved_models")

# Save in both formats
model.save("saved_models/emotion_model.keras")  # ✅ New safer format
model.save("saved_models/emotion_model.h5", save_format="h5")  # ✅ Legacy format

print("✅ Emotion detection model saved as both .keras and .h5 in saved_models/")
