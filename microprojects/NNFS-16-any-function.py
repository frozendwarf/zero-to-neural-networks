import matplotlib.pyplot as plt
import numpy as np

# -------------------------
# --------Variables--------
# -------------------------
lo, hi = -3, 3     
x = np.linspace(lo, hi, 500).reshape(-1, 1)
#y = 0.75*x**3 + 13*x**2 - 13*x - 2
y = x**5 + 1.2*x**4 + -5.75*x**3 - 4.65*x**2 + 5.2*x + 3


xIn = (x - (lo + hi)/2) / ((hi - lo)/2)   # now -1 to 1
yMean, yStd = y.mean(), y.std()
yIn = (y - yMean) / yStd                  # now mean 0, spread 1

# -------------------------
# --------FUNCTIONS--------
# -------------------------
def meanSquaredError(yPredicted, yTrue):
    return np.mean((yPredicted - yTrue) ** 2)


def ReLU(matrix):
    return np.maximum(0, matrix)

def dReLU(dvalues, weightedOutput):
    dvalues = dvalues.copy()
    dvalues[weightedOutput <= 0] = 0
    return dvalues


def Linear(matrix):
    return matrix


# -------------------------
# --------CLASSES----------
# -------------------------
class Layer:

    def __init__(self, n_inputs, n_neurons, activationFunction):
        self.weights = np.sqrt(2 / n_inputs) * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
        self.activationFunction = activationFunction
        self.weightedOutput = []
        self.activatedOutput = []

    def forward(self, inputs):
        self.inputs = inputs
        self.weightedOutput = np.dot(inputs, self.weights) + self.biases
        self.activatedOutput = self.activationFunction(self.weightedOutput)


class Network:

    def __init__(self, lossFunction):
        self.layers = []
        self.lossFunction = lossFunction
        self.loss = None

    def addLayer(self, layer):
        self.layers.append(layer)

    def forward(self, inputs):
        for layer in self.layers:
            layer.forward(inputs)
            inputs = layer.activatedOutput
        return self.layers[-1].activatedOutput  # Return prediction instead of plotting here

    def calculateLoss(self):
        outputLayer = self.layers[-1]
        self.loss = self.lossFunction(outputLayer.activatedOutput, yIn)

    def backward(self):
        outputLayer = self.layers[-1]
        dvalues = 2 * (outputLayer.activatedOutput-yIn)/len(yIn)
        for layer in reversed(self.layers):
       	    if layer.activationFunction == ReLU:
                dvalues = dReLU(dvalues, layer.weightedOutput)


            layer.dweights = np.dot(layer.inputs.T, dvalues)
            layer.dbiases = np.sum(dvalues, axis=0, keepdims=True)

            dvalues = np.dot(dvalues, layer.weights.T)

            layer.weights -= learningRate * layer.dweights
            layer.biases -= learningRate * layer.dbiases



model = Network(meanSquaredError)
model.addLayer(Layer(1, 64, ReLU))
model.addLayer(Layer(64, 64, ReLU))
model.addLayer(Layer(64, 1, Linear))

# -------------------------
# ------PLOT SETUP---------
# -------------------------
plt.ion()  # Turn on interactive mode
fig, ax = plt.subplots()
ax.plot(x, y, label="Target: f(x)", color="blue")
(pred_line,) = ax.plot(
    x, np.zeros_like(y), label="Prediction", color="red", linestyle="--"
)

ax.set_title("Sine Wave: y = sin(x)")
ax.set_xlabel("Angle (radians)")
ax.set_ylabel("Amplitude")
ax.set_ylim(-1.5, 1.5)  # Lock y-axis so the window doesn't jump around
ax.legend()
ax.grid(True)

# -------------------------
# -----TRAINING LOOP------
# -------------------------

learningRate = 0.1

ax.set_ylim(-15, 25)  # Focuses on the interesting wiggles around the origin

for i in range(2500):
    predictions = model.forward(xIn)
    model.calculateLoss()
    print(f"Iteration {i}: Loss = {model.loss:.4f}")
    model.backward()

    # Update the red line with new predictions and redraw
    pred_line.set_ydata(predictions * yStd + yMean)
    #ax.set_ylim(y.min() - 20, y.max() + 20)   # his old -1.5 to 1.5 would hide the curve
    plt.title(f"Iteration {i + 1} | Loss: {model.loss:.4f}")
    plt.pause(0.01)  # Pause briefly (in seconds) to render the frame

plt.ioff()  # Turn off interactive mode when done
plt.show()  # Keep the final window open
