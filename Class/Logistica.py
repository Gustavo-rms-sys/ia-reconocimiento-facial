import h5py
import numpy
import matplotlib.pyplot as pl
from scipy.optimize import fmin_bfgs


class Logistica:
    # regresion lineal
    def __init__(self):
        self.X = None
        self.y = None
        self.thetas = {}
        self.theta = None
        self.probabilidades = []
        self.lambda_reg = 0.0
        self.__historial = None

    # cargar variables características y variable objetivo
    def fit(self, x, y):
        m, n = x.shape
        columna_unos = numpy.ones((m, 1))
        self.X = numpy.append(columna_unos, x.reshape(m, -1), axis=1)
        self.y = y.reshape(-1, 1)
        self.theta = numpy.zeros(n + 1)

    def normalizar(self):
        miu = self.X[:, 1:].mean(0)
        desviacion = self.X[:, 1:].std(0)
        # Evitar división por cero al normalizar
        desviacion[desviacion == 0] = 1.0
        self.X[:, 1:] = (self.X[:, 1:] - miu) / desviacion

    # funcion costo (loss function)
    @staticmethod
    def sigmoide(z):
        return 1. / (1 + numpy.e ** (-z))

    # kernel polinomial
    @staticmethod
    def phi(x, grado):
        m = x.shape[0]
        x1 = x[:, 1]
        x2 = x[:, 2]
        salida = numpy.ones((m, 1))

        for i in range(1, grado + 1):
            for j in range(i + 1):
                r = x1 ** (i - j) * x2 ** (j)
                salida = numpy.append(salida, r.reshape(m, -1), axis=1)
        n = salida.shape[1]
        t = numpy.zeros(n)
        return salida, t

    def get_j(self, theta, etiqueta):
        theta = theta.reshape(-1, 1)
        y = self.y == etiqueta
        m = self.y.shape[0]
        h = self.sigmoide(self.X.dot(theta))
        param_reg = self.lambda_reg / (2 * m) * numpy.power(self.theta, 2).sum()
        j = (1. / m) * (-y.transpose().dot(numpy.log(h)) - (1 - y).transpose().dot(numpy.log(1 - h)))

        return j.sum() + param_reg

    # gradiente
    def get_gradiente(self, theta, etiqueta):
        theta = theta.reshape(-1, 1)
        m = self.X.shape[0]
        h = self.sigmoide(self.X.dot(theta))
        y = self.y == etiqueta
        error = h - y
        param_reg = self.lambda_reg / m * theta
        grad = 1 / m * self.X.T.dot(error)
        return grad.flatten() + param_reg.flatten()

    def graficar_historial(self):
        pl.plot(range(self.__historial.size), self.__historial)
        pl.grid()
        pl.xlabel = "iteraciones"
        pl.ylabel = r"$J(\theta)$"
        pl.title("Evolución de costo en el descenso de Gradente")
        pl.show()

    def graficar_lineal(self, modelo=False):
        pos_x = numpy.where(self.y == 1)
        neg_x = numpy.where(self.y != 1)
        pl.scatter(self.X[pos_x, 1], self.X[pos_x, 2], c='red', label="y=1")
        pl.scatter(self.X[neg_x, 1], self.X[neg_x, 2], c='blue', label="y=0")
        if modelo:
            pl.plot(self.X[:, 2], -self.theta[1] / self.theta[2] * self.X[:, 2])
        pl.grid()
        pl.xlabel = "x1"
        pl.ylabel = "x2"
        pl.legend()
        pl.show()

    def get_bfgs(self, etiqueta):
        m, n = self.X.shape
        t0 = numpy.ones(n)
        self.theta = fmin_bfgs(self.get_j, t0, fprime=self.get_gradiente, args=(etiqueta,))

    def graficar_polinomial(self, modelo=False):
        pos_x = numpy.where(self.y == 1)
        neg_x = numpy.where(self.y != 1)
        pl.scatter(self.X[pos_x, 1], self.X[pos_x, 2], c='red', label="y=1")
        pl.scatter(self.X[neg_x, 1], self.X[neg_x, 2], c='blue', label="y=0")
        if modelo:
            u = numpy.linspace(self.X[:, 1].min(), self.X[:, 1].max(), 50)
            v = numpy.linspace(self.X[:, 2].min(), self.X[:, 2].max(), 50)
            r = numpy.ones((1, 3))
            z = numpy.zeros((50, 50))
            for i in range(50):
                for j in range(50):
                    r[0, 1] = u[i]
                    r[0, 2] = v[j]
                    ft = self.phi(r, 6)[0]
                    z[i, j] = ft.dot(self.theta.reshape(-1, 1))
            pl.contour(u, v, z, levels=[0])
        pl.grid()
        pl.xlabel = "x1"
        pl.ylabel = "x2"
        pl.legend()
        pl.show()

    def descenso_gradiente_multiclase(self, alpha, epsilon=10e-6, itera=None, archivo=None):
        num_clases = 10
        for etiqueta in range(num_clases):
            print("Entrenando para clase", etiqueta)
            self.descenso_gradiente(alpha, epsilon, itera, archivo, etiqueta=etiqueta)
            # self.graficar_historial()

    def descenso_gradiente(self, alpha, epsilon=10e-6, itera=None, archivo=None, etiqueta=None):
        js = []
        theta = numpy.zeros(self.X.shape[1])
        i = 0
        while True:
            js.append(self.get_j(theta, etiqueta))
            theta = theta - alpha * self.get_gradiente(theta, etiqueta)
            if abs(self.get_j(theta, etiqueta) - js[-1]) < epsilon:
                break
            elif itera is not None:
                if i >= itera:
                    break
            i = i + 1
        self.theta = theta

        if archivo is not None:
            modelo = h5py.File(archivo, 'w')
            modelo.create_dataset("Theta", data=self.theta)
        print("Iteraciones: ", i)
        print("Costo mas bajo: ", js[-1])
        self.__historial = numpy.array(js)
        # print(self.theta)
        self.thetas[etiqueta] = self.theta

    def predecir(self, x):
        x = x.reshape(1, -1)  # Convertir el vector en una matriz de 1 fila
        m, n = x.shape
        x = numpy.append(numpy.ones((m, 1)), x, axis=1)
        h = self.sigmoide(self.theta.reshape(1, -1).dot(x.T))
        return h

    def predecir_multiclase(self, x):
        x = x.reshape(1, -1)
        m, n = x.shape
        x = numpy.append(numpy.ones((m, 1)), x, axis=1)

        # Calcular las probabilidades para cada clase usando el vector de parámetros self.theta
        probabilidades = []
        for etiqueta in range(10):  # Números del 1 al 9
            theta_etiqueta = self.thetas[etiqueta]  # Usar el theta correspondiente a la etiqueta actual
            h = self.sigmoide(theta_etiqueta.dot(x.T))
            probabilidades.append(h[0])  # Usamos h[0] para obtener el valor de probabilidad
        self.probabilidades = probabilidades
        # Encontrar la clase con la mayor probabilidad
        predicted_class = numpy.argmax(probabilidades)
        return predicted_class  # Sumamos 1 para ajustar las etiquetas de 0 a 8 a números del 1 al 9
