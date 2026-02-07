import numpy as np
from tensorflow import keras 
from tensorflow.keras import layers

#Training data

x=np.array([
    [1, 60],
    [2, 70],        
    [3, 80],
    [4, 90],
    [5, 100]
])

#Test scores
y=np.array([50, 55, 65, 80, 90])

#Build neural network
model = keras.Sequential([
    layers.Dense(16, activation="relu",
                  input_shape=(2,)),
                  layers.Dense(8, activation="relu"),
    layers.Dense(1)
])

#Compile the model
model.compile(optimizer="adam", loss="mean_squared_error")

#Train the model
model.fit(x, y, epochs=300, verbose=0)

print("training completed")

#make prediction
new_student = np.array([[4, 85]])
prediction = model.predict(new_student)

print("Predicted score:", round(float(prediction[0][0]), 3))