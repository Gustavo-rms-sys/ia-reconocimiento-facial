import cv2
import numpy as np
import h5py
from RedNeuronal import RedNeuronal

# Cargar el modelo entrenado
red = RedNeuronal()
red.cargar('data/red_entrenada.h5')

# Iniciar la captura de video
video = cv2.VideoCapture(0)
candidato = cv2.CascadeClassifier("data/haarcascade_frontalface_default.xml")

while True:
    ret, imagen = video.read()
    if not ret:
        break

    # Crear fondo negro para mostrar solo el rostro
    fondo_negro = np.zeros_like(imagen)

    # Detección de rostros
    rostros = candidato.detectMultiScale(imagen, scaleFactor=1.1, minNeighbors=6, minSize=(100, 100), flags=cv2.CASCADE_SCALE_IMAGE)
    for rostro in rostros:
        x, y, ancho, largo = rostro

        # Ajustar solo el ancho del rectángulo para hacerlo más estrecho
        ajuste_ancho = 0.2  # Porcentaje de reducción del ancho
        nuevo_ancho = int(ancho * (1 - ajuste_ancho))
        nuevo_x = int(x + (ancho - nuevo_ancho) / 2)  # Centrar el nuevo rectángulo

        # Validar si las dimensiones calculadas son válidas
        if nuevo_ancho > 0 and nuevo_x >= 0 and nuevo_x + nuevo_ancho <= imagen.shape[1] and y >= 0 and y + largo <= imagen.shape[0]:
            # Crear un rectángulo más estrecho que cubra el área ajustada del rostro
            cv2.rectangle(imagen, (nuevo_x, y), (nuevo_x + nuevo_ancho, y + largo), (0, 255, 0), 2)

            # Copiar solo el área del rostro ajustada a la imagen negra
            fondo_negro[y:y+largo, nuevo_x:nuevo_x+nuevo_ancho] = imagen[y:y+largo, nuevo_x:nuevo_x+nuevo_ancho]

            # Recortar y procesar el rostro detectado
            recorte_cara = imagen[y:y + largo, nuevo_x:nuevo_x + nuevo_ancho]
            cara = cv2.resize(recorte_cara, (28, 28), interpolation=cv2.INTER_AREA)
            cara_gris = cv2.cvtColor(cara, cv2.COLOR_BGR2GRAY)

            # Aplanar la imagen para ser procesada por la red
            cara_vector = cara_gris.flatten().reshape(1, -1) / 255.0  # Normalizar la imagen

            # Realizar la predicción
            prediccion, confianza = red.predecir(cara_vector)
            etiqueta = f'ID: {prediccion}, Confianza: {confianza:.2f}'

            # Mostrar la etiqueta en la imagen
            cv2.putText(fondo_negro, etiqueta, (nuevo_x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Mostrar la imagen con el fondo negro y el rostro
    cv2.imshow("Reconocimiento de Rostro", fondo_negro)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # 'q' o tecla Esc
        break

# Liberar la cámara y cerrar las ventanas
video.release()
cv2.destroyAllWindows()
