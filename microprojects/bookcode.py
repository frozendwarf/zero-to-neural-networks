import numpy as np
import nnfs
from timeit import timeit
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

	def backward(self, dvalues):

		self.dinputs = np.empty_like(dvalues)
	
		#calculates the gradient for each sample and add it to array of sample gradients
		for index, (single_output, single_dvalues) in enumerate(zip(self.output, dvalues)):
			single_output = single_output.reshape(-1,1)
			jacobian_matrix = np.diagflat(single_output) - np.dot(single_output, single_output.T)
			self.dinputs[index] = np.dot(jacobian_matrix, single_dvalues)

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


#all for a faster backward step, combines softamx activation with cross-entropy loss
class Activation_Softmax_Loss_CatergoricalCrossEntropy():

	def __init__(self):
		self.activation = Activation_Softmax()
		self.loss = Loss_CategoricalCrossentropy()

	def forward(self, inputs, y_true):
		self.activation.forward(inputs)
		self.output = self.activation.output
		return self.loss.calculate(self.output, y_true)

	def backward(self, dvalues, y_true):
		samples = len(dvalues)

		if len(y_true.shape) == 2:
			y_true = np.argmax(y_true, axis=1)

		self.dinputs = dvalues.copy()
		self.dinputs[range(samples), y_true] -= 1
		self.dinputs = self.dinputs / samples

X, y = spiral_data(samples=100, classes=3)

dense1 = Layer_Dense(2,3)
activation1 = Activation_ReLU()

dense2 = Layer_Dense(3,3)

#creates softmax classifiers combined loss and activation
loss_activation = Activation_Softmax_Loss_CatergoricalCrossEntropy()

#forward pass
dense1.forward(X)
activation1.forward(dense1.output)
dense2.forward(activation1.output)

#loss
loss = loss_activation.forward(dense2.output, y)

print(loss_activation.output[:5])
print('loss: ', loss)

#calculates and prints accuracy
predictions = np.argmax(loss_activation.output, axis=1)
if len(y.shape) == 2:
	y = np.argmax(y, axis=1)
accuracy = np.mean(predictions==y)

print('acc:', accuracy)

#backward pass
loss_activation.backward(loss_activation.output, y)
dense2.backward(loss_activation.output)
activation1.backward(dense2.dinputs)
dense1.backward(activation1.dinputs)

print(dense1.dweights)
print(dense1.dbiases)
print(dense2.dweights)
print(dense2.dbiases)