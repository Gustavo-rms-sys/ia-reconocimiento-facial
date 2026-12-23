import h5py
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical

# Cargar el dataset desde el archivo HDF5
archivo_h5 = 'data/grupo.h5'
with h5py.File(archivo_h5, 'r') as f:
    X = f['X'][:]
    y = f['y'][:]

# Normalizar los datos 
X = X / 255.0

# Convertir etiquetas a un formato categórico si hay más de una clase
y = to_categorical(y)

# Dividir los datos en conjunto de entrenamiento y de prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Definir la red neuronal
model = Sequential([
    Flatten(input_shape=(28, 28)),  # Aplanar las imágenes de 28x28
    Dense(128, activation='relu'),  # Capa densa con 128 neuronas
    Dense(64, activation='relu'),   # Capa densa con 64 neuronas
    Dense(y.shape[1], activation='softmax')  # Capa de salida con tantas neuronas como clases
])

# Compilar el modelo
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Entrenar el modelo
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.2)

# Evaluar el modelo en el conjunto de prueba
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=2)
print(f'\nPrecisión en el conjunto de prueba: {test_accuracy * 100:.2f}%')
