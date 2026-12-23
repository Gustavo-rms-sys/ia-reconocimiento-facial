import h5py
import numpy
import matplotlib.pyplot as pl
from scipy.optimize import fmin_bfgs

class Clasificador:

    def __init__(self, kernel='Lineal', grado=0):
        self.X = None
        self.y = None
        self.X_test = None
        self.y_test = None
        self.theta = None
        self.__historial = None
        self.kernel = kernel
        self.grado = grado
        self.lambda_reg = 0

    def fit(self, x, y, x_test=None, y_test=None, activation='sigmoide'):
        m, n = x.shape
        columna_unos = numpy.ones((m, 1))
        # Seleccionar la función de activación
        if activation == 'tanh':
            self.activation_func = self.tanh
        elif activation == 'relu':
            self.activation_func = self.relu
        elif activation == 'softmax':
            self.activation_func = self.softmax
        else:
            self.activation_func = self.sigmoide
        self.X = numpy.append(columna_unos, x.reshape(m, -1), axis=1)
        if self.kernel == 'Polinomial':
            self.X, self.theta = self.phi(self.X, self.grado)
        self.y = y.reshape(-1, 1)
        if x_test is not None:
            self.X_test = numpy.append(columna_unos, x_test.reshape(m, -1), axis=1)
            self.y_test = y_test.reshape(-1, 1)
        self.theta = numpy.zeros(n + 1)

    def normalizar(self):
        miu = self.X[:, 1:].mean(0)
        desviacion = self.X[:, 1:].std(0)
        self.X[:, 1:] = (self.X[:, 1:] - miu) / desviacion

    def set_lambda(self, l):
        self.lambda_reg = l

    def cargar_parametros(self, archivo):
        f = h5py.File(archivo, 'r')
        self.theta = f["Theta"][:]
        f.close()

    @staticmethod
    def sigmoide(z):
        return 1. / (1 + numpy.e ** (-z))

    @staticmethod
    def tanh(z):
        return numpy.tanh(z)

    @staticmethod
    def relu(z):
        return numpy.maximum(0, z)

    @staticmethod
    def softmax(z):
        exp_z = numpy.exp(z)
        return exp_z / numpy.sum(exp_z, axis=1, keepdims=True)

    # kernel polinomial
    @staticmethod
    def phi(x, grado):
        m = x.shape[0]
        x1 = x[:, 1]
        x2 = x[:, 2]
        salida = numpy.ones((m, 1))

        for i in range(1, grado + 1):
            for j in range(i + 1):
                r = x1 ** (i-j) * x2 ** (j)
                salida = numpy.append(salida, r.reshape(m, -1), axis=1)
        n = salida.shape[1]
        t = numpy.ones(n)
        return salida, t

    # funcion costo, entropia cruzada
    def get_j(self, theta, etiq=None):
        theta = theta.reshape(-1, 1)
        m = self.y.shape[0]
        if etiq is not None:
            y = (self.y == etiq)
        else:
            y = (self.y == etiq)
        h = self.sigmoide(self.X.dot(theta))
        j = (1. / m) * (-y.transpose().dot(numpy.log(h)) - (1 - y).transpose().dot(numpy.log(1 - h)))
        param_reg = self.lambda_reg / (2 * m) * (numpy.power(self.theta, 2).sum())
        return j.sum() + param_reg

    # gradiente
    def get_gradiente(self, theta, etiq=None):
        theta = theta.reshape(-1, 1)
        m = self.X.shape[0]
        if etiq is not None:
            y = (self.y == etiq)
        else:
            y = self.y

        h = self.sigmoide(self.X.dot(theta))
        error = h - y
        grad = 1 / m * self.X.T.dot(error)
        param_reg = self.lambda_reg / m * theta
        return grad.flatten() + param_reg.flatten()

    def descenso_gradiente(self, alpha, epsilon=10e-6, itera=None, archivo=None):
        js = []
        theta = numpy.zeros(self.X.shape[1])
        i = 0
        while True:
            js.append(self.get_j(theta))
            theta = theta - alpha * self.get_gradiente(theta)
            if abs(self.get_j(theta) - js[-1]) < epsilon:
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

    def get_bfgs(self, etiqueta=None, archivo=None):
        m, n = self.X.shape
        t0 = numpy.ones(n)
        self.theta = fmin_bfgs(self.get_j, t0, fprime=self.get_gradiente, args=(etiqueta,))
        if archivo is not None:
            modelo = h5py.File(archivo, 'w')
            modelo.create_dataset("Theta", data=self.theta)


    def predecir(self, x):
        m, n = x.shape
        x = numpy.append(numpy.ones((1, m)), x, axis=1)
        h = self.sigmoide(x.dot(self.theta))
        if h.size == 1:
            res = h > 0.5
            return int(res), h[0]
        return numpy.argmax(h.flatten()), h.flatten()[numpy.argmax(h.flatten())]

    def graficar_historial(self):
        pl.plot(range(self.__historial.size), self.__historial)
        pl.grid()
        pl.xlabel = "iteraciones"
        pl.ylabel = r"$J(\theta)$"
        pl.title("Evolución de costo en el descenso de Gradente")
        pl.show()

    def get_uno_vs_resto(self, archivo=None):
        etiquetas = numpy.unique(self.y)
        m, n = self.X.shape
        theta = numpy.zeros((n, etiquetas.size))
        for e in etiquetas:
            self.get_bfgs(e)
            theta[:, e] = self.theta
        self.theta = theta
        if archivo is not None:
            modelo = h5py.File(archivo, 'w')
            modelo.create_dataset("Theta", data=self.theta)


    def graficar_modelo(self, modelo=False):
        pos_x = numpy.where(self.y == 1)
        neg_x = numpy.where(self.y != 1)
        pl.scatter(self.X[pos_x, 1], self.X[pos_x, 2], c='red', label="y=1")
        pl.scatter(self.X[neg_x, 1], self.X[neg_x, 2], c='blue', label="y=0")
        if modelo:
            if self.kernel == "Lineal":
                pl.plot(self.X[:, 2], - self.theta[1] / self.theta[2] * self.X[:, 2])
            else:
                u = numpy.linspace(-1, 1.2, 50)
                v = numpy.linspace(-1, 1.2, 50)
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
