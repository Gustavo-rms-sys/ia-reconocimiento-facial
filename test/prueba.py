import cv2
import os

def capturar_imagenes():
    while True:
        # Ingresar el nombre del compañero
        nombre_compañero = input("Ingrese el nombre del compañero: ")
        # Ruta donde se guardarán las imágenes
        ruta_carpeta = f"photo/{nombre_compañero}"
        
        # Crear la carpeta si no existe
        if not os.path.exists(ruta_carpeta):
            os.makedirs(ruta_carpeta)
        
        # Preguntar si está listo para capturar imágenes
        continuar = input("¿Está listo para capturar las imágenes? [S]i o [N]o: ").strip().lower()
        if continuar == 'n':
            print("Finalizando programa...")
            break
        
        # Iniciar la captura de video
        video = cv2.VideoCapture(0)
        if not video.isOpened():
            print("No se pudo abrir la cámara.")
            return

        contador = 0
        while contador < 300:
            ret, imagen = video.read()
            if not ret:
                print("No se pudo capturar la imagen.")
                break
            
            # Mostrar la matriz de la imagen en la terminal
            print(imagen)
            
            # Convertir la imagen a escala de grises
            gris = cv2.cvtColor(imagen, cv2.COLOR_RGB2GRAY)
            # Guardar la imagen en la carpeta con el nombre correspondiente
            cv2.imwrite(f"{ruta_carpeta}/{nombre_compañero}_{contador}.jpg", gris)
            contador += 1

            # Mostrar la imagen en una ventana para referencia
            cv2.imshow("Capturando Imagenes", imagen)

            # Esperar un breve momento (100 ms) y permitir salir con 'q'
            if cv2.waitKey(100) & 0xFF == ord('q'):
                break
        
        # Liberar la cámara y cerrar las ventanas
        video.release()
        cv2.destroyAllWindows()

        # Preguntar si desea seguir capturando imágenes de otro compañero
        seguir = input("¿Desea capturar imágenes de otro compañero? [S]i o [N]o: ").strip().lower()
        if seguir == 'n':
            print("Finalizando programa...")
            break

# Llamada a la función principal
capturar_imagenes()

