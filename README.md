# Reconocimiento facial con red neuronal propia

Reconocimiento facial en tiempo real desde la webcam. La detección usa el clasificador
Haar de OpenCV; la **clasificación la hace una red neuronal implementada desde cero**
con `numpy` y `scipy.optimize`, sin Keras ni PyTorch.

*Real-time webcam face recognition. Detection uses OpenCV's Haar cascade; classification
runs on a neural network written from scratch with numpy — no Keras, no PyTorch.*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)

---

## Por qué sin framework

El objetivo del proyecto era entender la mecánica, no usarla de caja negra.
`Class/RedNeuronal.py` implementa a mano:

- Propagación hacia adelante con dos capas ocultas (`theta1`, `theta2`)
- Función de coste con **regularización L2** (`lambda_`)
- Retropropagación del gradiente
- Optimización con `scipy.optimize.minimize`

`Class/Logistica.py` y `Class/Clasificador.py` contienen la regresión logística y el
clasificador que sirvieron de línea base para comparar.

## Cómo funciona

```
 Webcam ──► Haar cascade ──► recorte del rostro ──► escala de grises 28×28
                                                            │
                                                            ▼
                                            vector de 784 características
                                                            │
                                                            ▼
                                        RedNeuronal.predecir() ──► etiqueta
```

El recorte se normaliza a 28×28 en escala de grises y se aplana a un vector de 784
valores, el mismo formato que usa MNIST. Eso mantiene la red pequeña y entrenable en
una máquina normal.

## Estructura

```
Class/                 La red y los clasificadores, como librería
  RedNeuronal.py       red neuronal desde cero (numpy + scipy)
  Logistica.py         regresión logística
  Clasificador.py      clasificador base

run/                   Los tres pasos del flujo
  CaptureFace.py       1. construye tu dataset desde la webcam
  TrainingRedNeuronal.py  2. entrena y guarda el modelo
  FacialRecognition.py 3. reconoce en tiempo real

test/                  Pruebas y experimentos
  TrainingDataset.py   carga y preparación del conjunto
  Troch.py             contraste contra una implementación con framework
  prueba.py

data/
  haarcascade_frontalface_default.xml   detector de rostros de OpenCV
```

## Uso

```bash
pip install numpy scipy opencv-python h5py
```

### 1 · Construye tu dataset

```bash
cd run
python CaptureFace.py
```

Pide un nombre y crea `photo/<nombre>/` con las capturas de tu cara. Repite el proceso
con cada persona que quieras reconocer.

### 2 · Entrena

```bash
python TrainingRedNeuronal.py
```

Genera el modelo en `data/red_entrenada.h5`.

### 3 · Reconoce

```bash
python FacialRecognition.py
```

Abre la webcam y etiqueta los rostros que detecta. `q` para salir.

## Sobre los datos

**Este repositorio no incluye ningún rostro ni modelo entrenado**, a propósito.

Las imágenes faciales son datos biométricos: identifican a una persona y no se pueden
cambiar como una contraseña. Publicar el dataset de clase habría expuesto las caras de
personas que no dieron su consentimiento para ello.

Por eso `.gitignore` excluye `photo/` y `*.h5`. Construye tu propio conjunto con
`CaptureFace.py` — son dos minutos por persona, y los datos se quedan en tu máquina.

El único binario incluido es `haarcascade_frontalface_default.xml`, el detector que
distribuye OpenCV bajo su propia licencia.

---

<sub>Proyecto académico · Inteligencia Artificial II · Escuela Militar de Ingeniería (EMI)</sub>
