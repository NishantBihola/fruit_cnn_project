import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# =============================
# 1. Dataset Directories
# =============================
train_dir = r"data\fruits-360_original-size\fruits-360-original-size\Training"
test_dir = r"data\fruits-360_original-size\fruits-360-original-size\Test"


datagen = ImageDataGenerator(rescale=1./255)

train_data = datagen.flow_from_directory(
    train_dir, target_size=(100,100), batch_size=32, class_mode="categorical"
)

test_data = datagen.flow_from_directory(
    test_dir, target_size=(100,100), batch_size=32, class_mode="categorical", shuffle=False
)

num_classes = len(train_data.class_indices)

# =============================
# 2. Define CNN Model
# =============================
model = Sequential([
    Conv2D(16, (2,2), activation="relu", input_shape=(100,100,3)),
    MaxPooling2D(pool_size=(2,2)),

    Conv2D(32, (2,2), activation="relu"),
    MaxPooling2D(pool_size=(2,2)),

    Conv2D(64, (2,2), activation="relu"),
    MaxPooling2D(pool_size=(2,2)),

    Conv2D(64, (2,2), activation="relu"),
    MaxPooling2D(pool_size=(2,2)),

    Dropout(0.3),
    Flatten(),
    Dense(150, activation="relu"),
    Dropout(0.4),
    Dense(num_classes, activation="softmax")
])

model.compile(optimizer="rmsprop", loss="categorical_crossentropy", metrics=["accuracy"])
model.summary()

# =============================
# 3. Train the Model
# =============================
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=30,
    batch_size=32
)

# =============================
# 4. Evaluate Performance
# =============================
loss, accuracy = model.evaluate(test_data)
print(f"Test Accuracy: {accuracy:.4f}")

# =============================
# 5. Confusion Matrix
# =============================
y_pred = model.predict(test_data)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = test_data.classes

cm = confusion_matrix(y_true, y_pred_classes)

plt.figure(figsize=(20,15))
sns.heatmap(cm, cmap="Blues", annot=False)
plt.title("Confusion Matrix")
plt.show()
