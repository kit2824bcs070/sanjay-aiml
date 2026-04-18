import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("mri_xray_model.h5")

class_names = ['MRI','Xray']

img = image.load_img("test.jpg", target_size=(224,224))
img = image.img_to_array(img)/255.0
img = np.expand_dims(img, axis=0)

pred = model.predict(img)

print("MRI:", pred[0][0])
print("Xray:", pred[0][1])

print("Prediction:", class_names[np.argmax(pred)])