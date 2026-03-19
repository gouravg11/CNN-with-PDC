import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

import time

model = tf.keras.models.load_model("cnn_model.h5")

class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

img_path = "zebra1.jpg"

img = image.load_img(img_path, target_size=(32, 32))
img_array = image.img_to_array(img)

img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

start = time.time()

prediction = model.predict(img_array)

end = time.time()

inference_time = end - start

predicted_class = np.argmax(prediction[0])

print("Inference Tiem :", inference_time)
print("Probability:", prediction)
print("Predicted class:", class_names[predicted_class])

plt.figure(figsize=(10,5))

probs = prediction[0]

plt.bar(class_names, probs)

plt.xticks(rotation=45)
plt.ylabel("Probability")
plt.xlabel("Classes")
plt.title("Probability Distribution")

plt.show()
