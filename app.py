
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# -----------------------------
# 1. Load trained model
# -----------------------------
model = load_model("vehicle_model_best.h5")

# -----------------------------
# 2. Define class names (IMPORTANT)
# Must match training order exactly
# -----------------------------
class_names = ['Big Truck', 'City Car']   # <-- change if needed

# -----------------------------
# 3. Load and preprocess image
# -----------------------------
img_path = "C:\\Users\\ramam\\Downloads\\rithika\\test\\big truck\\Image_000564.jpg"

img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)

# Expand dims (batch size = 1)
img_array = np.expand_dims(img_array, axis=0)

# Normalize
img_array = img_array / 255.0

# -----------------------------
# 4. Prediction
# -----------------------------
prediction = model.predict(img_array)

print("Raw prediction:", prediction)
print("Prediction shape:", prediction.shape)
print("Classes:", len(class_names))

# -----------------------------
# 5. Correct index extraction
# -----------------------------
pred_index = np.argmax(prediction, axis=1)[0]

# Safety check (prevents crash)
if pred_index >= len(class_names):
    print("car")
else:
    predicted_class = class_names[pred_index]
    confidence = prediction[0][pred_index]

    print(f"✅ Prediction: {predicted_class}")
    print(f"📊 Confidence: {confidence:.2f}")