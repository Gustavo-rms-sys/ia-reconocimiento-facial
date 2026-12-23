import h5py
import numpy as np
from sklearn.model_selection import train_test_split
from RedNeuronal import RedNeuronal

# Cargar el dataset desde el archivo HDF5
archivo_h5 = 'data/persona.h5'
with h5py.File(archivo_h5, 'r') as f:
    X = f['X'][:]
    y = f['y'][:]

# Normalizar los datos
X = X / 255.0

# Dividir los datos en conjunto de entrenamiento y de prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Inicializar la red neuronal
red = RedNeuronal()
red.capa1 = X_train.shape[1]  # Número de características (784 para 28x28)
red.capa2 = 25  # Número de unidades en la capa oculta (ajustable)
red.capa3 = len(np.unique(y))  # Número de clases (diferentes etiquetas)

# Inicializar los parámetros
red.inicializar_parametros()

# Ajustar la red con los datos de entrenamiento
red.fit(X_train, y_train)

# Entrenar la red neuronal
red.entrenar(destino='data/red_entrenada.h5', epocas=50)  # Ajusta el número de épocas según sea necesario

# Evaluar la red neuronal con los datos de prueba
correctos = 0
for i in range(X_test.shape[0]):
    pred, _ = red.predecir(X_test[i, :])
    if pred == y_test[i]:
        correctos += 1

precision = correctos / X_test.shape[0]
print(f'Precisión en el conjunto de prueba: {precision * 100:.2f}%')
