# Forma Estatica
import numpy as np
import h5py
from scipy.optimize import minimize

class RedNeuronal:

    def __init__(self):
        self.X = None
        self.y = None
        self.theta1 = None
        self.theta2 = None
        self.lambda_ = 1
        self.capa1 = None
        self.capa2 = None
        self.capa3 = None

    def fit(self, x, y):
        self.X = x
        self.y = y.astype(int)  # Asegúrate de que las etiquetas sean enteros

    def inicializar_parametros(self, epsilon=0.12):
        self.theta1 = np.random.rand(self.capa2, (self.capa1 + 1)) * 2 * epsilon - epsilon
        self.theta2 = np.random.rand(self.capa3, (self.capa2 + 1)) * 2 * epsilon - epsilon

    def get_sigmoide(self, z):
        return 1 / (1 + np.exp(-z))

    def get_derivada_sigmoide(self, z):
        return self.get_sigmoide(z) * (1 - self.get_sigmoide(z))

    def fun_costo_gradiente(self, t):
        # Armamos la red, es decir los parametros t1, t2
        t1 = t[:self.capa2 * (self.capa1 + 1)]
        t1 = t1.reshape(self.capa2, self.capa1 + 1)
        t2 = t[self.capa2 * (self.capa1 + 1):]
        t2 = t2.reshape(self.capa3, self.capa2 + 1)

        m, n = self.X.shape

        # Computamos h(x) con front propagation
        # Capa 1
        a1 = np.concatenate([np.ones((m, 1)), self.X], axis=1) # a1 -> 5000 x 401
        a2 = self.get_sigmoide(a1.dot(t1.T))# a2 -> 5000 x 25
        a2 = np.concatenate([np.ones((a2.shape[0], 1)), a2], axis=1) # a2 -> 5000 x 26
        a3 = self.get_sigmoide(a2.dot(t2.T)) # 5000 x 10 ---- h = a3
        # Vectorizamos y
        y_vec = np.eye(self.capa3)[(self.y.reshape(-1) - 1).astype(int)]

        # Computar J (entropia cruzada)
        param_reg = (self.lambda_ / (2 * m)) * (np.sum(np.square(t1[:, 1:])) + np.sum(np.square(t2[:, 1:])))
        j = -1 / m * np.sum(np.log(a3) * y_vec + np.log(1 - a3) * (1 - y_vec)) + param_reg

        # Computamos gradiente utilizamos bac propagation
        delta3 = a3 - y_vec # delta3 -> 5000 x 10
        delta2 = delta3.dot(t2)[:, 1:] * self.get_derivada_sigmoide(a1.dot(t1.T))

        #Computamos Acumulado
        delta_acum1 = delta2.T.dot(a1) # delta-acum1 -> 25 x 401
        delta_acum2 = delta3.T.dot(a2) # delta-acum2 -> 10 x 26

        #computo del gradiente
        grad1 = 1 / m * delta_acum1
        grad2 = 1 / m * delta_acum2

        grad1[:, 1:] = grad1[:, 1:] + self.lambda_ / m * t1[:, 1:]
        grad2[:, 1:] = grad2[:, 1:] + self.lambda_ / m * t2[:, 1:]

        grad = np.concatenate([grad1.flatten(), grad2.flatten()])
        return j, grad

    def entrenar(self, destino, epocas=1):
        j_grad = lambda p: self.fun_costo_gradiente(p)
        theta_inic = np.concatenate([self.theta1.flatten(), self.theta2.flatten()])
        #
        for e in range(epocas):
            print("epocas ", e, " de ", epocas)
            res = minimize(j_grad, theta_inic, jac=True, method="TNC", options={'maxfun':100})
            theta_inic = res.x
        optimos = theta_inic
        #
        self.theta1 = optimos[: self.capa2 * (self.capa1 + 1)].reshape(self.capa2, self.capa1 + 1)
        self.theta2 = optimos[self.capa2 * (self.capa1 + 1):].reshape(self.capa3, self.capa2 + 1)

        arch = h5py.File(destino, "w")
        arch.create_dataset("Theta1", data = self.theta1)
        arch.create_dataset("Theta2", data = self.theta2)
        arch.close()

    def predecir(self, imagen):
        a1 = np.concatenate([np.ones((1, 1)), imagen], axis=1)

        a2 = self.get_sigmoide(a1.dot(self.theta1.T))
        a2 = np.concatenate([np.ones((1, 1)), a2], axis=1)

        a3 = self.get_sigmoide(a2.dot(self.theta2.T))
        return a3.argmax(), a3 [-1][a3.argmax()]
        #return a3.argmax(), a3[0, a3.argmax()]

    def cargar(self, archivo):
        arch = h5py.File(archivo, "r")
        self.theta1 = arch["Theta1"][:]
        self.theta2 = arch["Theta2"][:]
        arch.close()
