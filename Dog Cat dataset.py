# ===============================================================
# PART 1: SETUP AND DATA PREPARATION
# ===============================================================
print("--- PART 1: SETUP AND DATA PREPARATION ---")

# Step 1.1: Set up Kaggle API
from google.colab import files
import os
import zipfile

# Upload your kaggle.json file when prompted
print("Please upload the 'kaggle.json' file you downloaded from your Kaggle account.")
if not os.path.exists('kaggle.json'):
    files.upload()

# Move the file to the correct directory and set permissions
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json
print("Kaggle API setup complete.")

# Step 1.2: Download and Unzip the Dataset
!kaggle competitions download -c dogs-vs-cats

# Unzip the main file, then the train/test files
with zipfile.ZipFile('dogs-vs-cats.zip', 'r') as main_zip:
    main_zip.extractall()
with zipfile.ZipFile('train.zip', 'r') as zip_ref:
    zip_ref.extractall('train_data')
with zipfile.ZipFile('test1.zip', 'r') as zip_ref:
    zip_ref.extractall('test_data')
print("Dataset downloaded and unzipped.")

# Step 1.3: Organize the Training Data
print("Organizing training data into 'cats' and 'dogs' subdirectories...")
os.makedirs('train_data/cats', exist_ok=True)
os.makedirs('train_data/dogs', exist_ok=True)

train_files = os.listdir('train_data/train')
for filename in train_files:
    if filename.startswith('cat'):
        os.rename(f'train_data/train/{filename}', f'train_data/cats/{filename}')
    elif filename.startswith('dog'):
        os.rename(f'train_data/train/{filename}', f'train_data/dogs/{filename}')

os.rmdir('train_data/train')
print("Data preparation complete.")

# ===============================================================
# PART 2: TRAIN THE CNN MODEL
# ===============================================================
print("\n--- PART 2: TRAINING THE CNN MODEL ---")
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import image_dataset_from_directory

# Parameters
TRAIN_DIR = 'train_data'
IMG_HEIGHT = 128
IMG_WIDTH = 128
BATCH_SIZE = 64

# Load the dataset
train_ds = image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="training", seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE)

val_ds = image_dataset_from_directory(
    TRAIN_DIR, validation_split=0.2, subset="validation", seed=123,
    image_size=(IMG_HEIGHT, IMG_WIDTH), batch_size=BATCH_SIZE)

# Build the CNN Model
model = Sequential([
    tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    tf.keras.layers.Rescaling(1./255),
    Conv2D(32, 3, activation='relu'), MaxPooling2D(),
    Conv2D(64, 3, activation='relu'), MaxPooling2D(),
    Conv2D(128, 3, activation='relu'), MaxPooling2D(),
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model (this will take several minutes)
model.fit(train_ds, validation_data=val_ds, epochs=15)

# Save the model
model.save('dogs_vs_cats_classifier.keras')
print("\nModel trained and saved as dogs_vs_cats_classifier.keras")

# ===============================================================
# PART 3: VISUALIZE PREDICTIONS ON TEST IMAGES
# ===============================================================
print("\n--- PART 3: VISUALIZING PREDICTIONS ---")
import matplotlib.pyplot as plt
import numpy as np
import random
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load the model we just trained
model = load_model('dogs_vs_cats_classifier.keras')
TEST_DIR = 'test_data/test1'
class_names = ['Cat', 'Dog']

# Get 10 random test images
test_filenames = os.listdir(TEST_DIR)
random_samples = random.sample(test_filenames, 10)

plt.figure(figsize=(15, 8))
print("Displaying 10 random test images with their predictions...")

for i, filename in enumerate(random_samples):
    plt.subplot(2, 5, i + 1)

    # Load and preprocess the image
    img_path = os.path.join(TEST_DIR, filename)
    img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img)
    img_array_expanded = np.expand_dims(img_array, axis=0)

    # Make a prediction
    prediction = model.predict(img_array_expanded, verbose=0)[0][0]
    predicted_label = class_names[1] if prediction > 0.5 else class_names[0]

    # Display the image and the prediction
    plt.imshow(img)
    plt.title(f"Prediction: {predicted_label}")
    plt.axis('off')

plt.tight_layout()
plt.show()
print("\nProcess complete.")