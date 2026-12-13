import numpy as np
import nnfs
from nnfs.datasets import spiral_data

nnfs.init()

class Layer_Dense:
	def __init__(self, n_inputs, n_neurons):
		self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
		self.biases = np.zeros((1, n_neurons))


	def forward(self, inputs):
		self.inputs = inputs
		self.output = np.dot(inputs, self.weights) + self.biases


	def backward(self, dvalues):
		self.dweights = np.dot(self.inputs.T, dvalues) #chain rule partial derivative of loss with respect to weights
		#we add the weighted sums and biases to get the overall vector as a layer has multiple results
		self.dbiases = np.sum(dvalues, axis=0, keepdims=True) 
		#gradient of values?
		self.dinputs = np.dot(dvalues, self.weights.T)

class Activation_ReLU:
	def forward(self, inputs):
		self.inputs = inputs
		self.output = np.maximum(0, inputs)

	def backward(self, dvalues):
		self.dinputs = dvalues.copy()
		self.dinputs[self.inputs <= 0] = 0

class Activation_Softmax:
	def forward(self, inputs):
		exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
		probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
		self.output = probabilities

class Loss:
	def calculate(self, output, y):
		sample_losses = self.forward(output, y)

		data_loss = np.mean(sample_losses)
		return data_loss	

class Loss_CategoricalCrossentropy(Loss):
	def forward(self, y_pred, y_true):
		samples = len(y_pred)

		#prevents -np.log(0) and stops mean being dragged to any value
		y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7) 

		#for array pointing to relevant index
		if len(y_true.shape) == 1:
			correct_confidences = y_pred_clipped[range(samples), y_true]

		#for one hot encoded matrix, where the 1 in each row shares the same index
		elif len(y_true.shape) == 2:
			correct_confidences = np.sum(y_pred_clipped * y_true, axis=1)

		negative_log_likelihoods = -np.log(correct_confidences)
		return negative_log_likelihoods

	def backward(self, dvalues, y_true):
		samples = len(dvalues)
		labels = len(dvalues[0])

		#turn labels into one-hot vectors
		if len(y_true.shape) == 1:
			y_true = np.eye(labels)[y_true]

 		self.dinputs = -y_true / dvalues
 		self.dinputs = self.dinputs / samples

X, y = spiral_data(samples=100, classes=3)

dense1 = Layer_Dense(2,3)
activation1 = Activation_ReLU()
dense2 = Layer_Dense(3,3)
activation2 = Activation_Softmax()

loss_function = Loss_CategoricalCrossentropy()

lowest_loss = 999999999
best_dense1_weights = dense1.weights.copy()
best_dense1_biases = dense1.biases.copy()
best_dense2_weights = dense2.weights.copy()
best_dense2_biases = dense2.biases.copy()

for iteration in range(10000):

	dense1.weights += 0.05 * np.random.randn(2,3)
	dense1.biases += 0.05 * np.random.randn(1,3)
	dense2.weights += 0.05 * np.random.randn(3,3)
	dense2.biases += 0.05 * np.random.randn(1,3)

	dense1.forward(X)
	activation1.forward(dense1.output)
	dense2.forward(activation1.output)
	activation2.forward(dense2.output)

	loss = loss_function.calculate(activation2.output, y)

	predictions = np.argmax(activation2.output, axis=1)
	accuracy = np.mean(predictions==y)

	if loss < lowest_loss:
		print('new set of weights found, iteration:', iteration, 
			'loss:', loss, 'acc:', accuracy)
		best_dense1_weights = dense1.weights.copy()
		best_dense1_biases = dense1.biases.copy()
		best_dense2_weights = dense2.weights.copy()
		best_dense2_biases = dense2.biases.copy()
		lowest_loss = loss
	else:
		dense1.weights = best_dense1_weights.copy()
		dense1.biases = best_dense1_biases.copy()
		dense2.weights = best_dense2_weights.copy()
		dense2.biases = best_dense2_biases.copy()


