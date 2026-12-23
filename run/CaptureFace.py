import cv2
import os
from time import time
import numpy
import h5py

# Ingresar el nombre del archivo donde se guardarán las capturas
nombre = input("Ingrese el nombre del archivo para guardar las imágenes: ")
if not os.path.exists("photo/" + nombre):
    os.mkdir("photo/" + nombre)

candidato = cv2.CascadeClassifier("data/haarcascade_frontalface_default.xml")
video = cv2.VideoCapture(0)

intervalo = time()
cont_cap = 0
id = 1

X = numpy.empty((0, 784), dtype=numpy.uint8)  # Ajustado para 28x28
Y = numpy.empty((0, 1))

print(X.shape)
while True:
    ret, imagen = video.read()
    fondo_negro = numpy.zeros_like(imagen)
    rostros = candidato.detectMultiScale(imagen, scaleFactor=1.1, minNeighbors=6, minSize=(100, 100), flags=cv2.CASCADE_SCALE_IMAGE)
    for rostro in rostros:
        x, y, ancho, largo = rostro

        # Ajustar solo el ancho del rectángulo para hacerlo más estrecho
        ajuste_ancho = 0.2  # Porcentaje de reducción del ancho
        nuevo_ancho = int(ancho * (1 - ajuste_ancho))
        nuevo_x = int(x + (ancho - nuevo_ancho) / 2)  # Centrar el nuevo rectángulo

        # Validar si las dimensiones calculadas son válidas
        if nuevo_x >= 0 and nuevo_x + nuevo_ancho <= imagen.shape[1] and y >= 0 and y + largo <= imagen.shape[0]:
            # Crear un rectángulo más estrecho que cubra el área ajustada del rostro
            cv2.rectangle(imagen, (nuevo_x, y), (nuevo_x + nuevo_ancho, y + largo), (0, 255, 0), 2)

            # Copiar solo el área del rostro ajustada a la imagen negra
            fondo_negro[y:y+largo, nuevo_x:nuevo_x+nuevo_ancho] = imagen[y:y+largo, nuevo_x:nuevo_x+nuevo_ancho]

            recorte_cara = imagen[y:y + largo, nuevo_x:nuevo_x + nuevo_ancho]
            print(recorte_cara.shape)

            if recorte_cara.shape[0] == 0 or recorte_cara.shape[1] == 0:
                break

            cara = cv2.resize(recorte_cara, (28, 28), interpolation=cv2.INTER_AREA)

            # Convertimos a escala de grises
            cara = cv2.cvtColor(cara, cv2.COLOR_BGR2GRAY)
            if intervalo + 0.25 <= time():
                xdd = cara.reshape(1, 784)  # Ajustado para 28x28
                X = numpy.concatenate((X, xdd), axis=0)
                Y = numpy.concatenate((Y, numpy.array([[id]])), axis=0)

                if ret:
                    cv2.imwrite('photo/' + nombre + '/' + str(cont_cap) + '.png', cara)
                    print("Captura exitosa.")
                    cont_cap += 1
                intervalo = time()

    # Mostrar la imagen con el fondo negro y el rostro
    cv2.imshow("Rostro", fondo_negro)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # 'q' o tecla Esc
        break

if os.path.exists("data/persona.h5"):
    data = h5py.File("data/persona.h5", "r")
    X = numpy.concatenate((X, data['X'][:]), axis=0)
    Y = numpy.concatenate((Y, data['y'][:]), axis=0)
    data.close()

arch = h5py.File("data/persona.h5", "w")
arch.create_dataset("X", data=X)
arch.create_dataset("y", data=Y)
arch.close()

video.release()
cv2.destroyAllWindows()
