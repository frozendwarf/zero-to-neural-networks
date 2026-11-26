#This is my attempt of making a neural network from complete scratch, no libraries - ok except from math AND copy. 
#OKAY and random
#and now matplotlib to see results

#The following training data I got chatGPT to generate for me, the idea is I am predicting server failure:
# Training data for a server failure classification neural network.
# Each input contains:
#   [server_temperature, CPU_usage]
#   Temperature is measured in degrees Celsius.
#   CPU usage is a percentage from 0 to 100.
#
# Each corresponding output is the correct classification:
#   0 = Normal operation
#   1 = Server under heavy load
#   2 = High risk of server failure
#
# These are illustrative training examples, not real failure predictions.
# The network will learn patterns linking server conditions to classifications.

import math
import copy
import random
import matplotlib.pyplot as plt

X = [
    [35, 20],
    [40, 30],
    [32, 15],
    [45, 40],
    [50, 85],
    [55, 90],
    [48, 95],
    [60, 80],
    [75, 95],
    [85, 90],
    [90, 98],
    [80, 100],
]

y = [
    0,  # Normal operation
    0,  # Normal operation
    0,  # Normal operation
    0,  # Normal operation
    1,  # Heavy load
    1,  # Heavy load
    1,  # Heavy load
    1,  # Heavy load
    2,  # High failure risk
    2,  # High failure risk
    2,  # High failure risk
    2,  # High failure risk
]

#-------------------------
#--------FUNCTIONS--------
#-------------------------
def dotProduct(vector1, vector2):
	output = 0
	for i, val in enumerate(vector1):
		output += val * vector2[i]
	return output

def addBiases(matrix, biases):
    return [[v + b for v, b in zip(vector, biases)] for vector in matrix]

def clip(matrix, minimum, maximum):
    return [[max(minimum, min(v, maximum)) for v in row] for row in matrix]

def noiseMatrix(rows, columns, magnitude):
	matrix = []
	for row in range(rows):
		resultRow = []
		for colum in range(columns):
			resultRow.append(random.normalvariate(mu=0.0, sigma=1.0) * magnitude)
		matrix.append(resultRow)
	return matrix

def transpose(array):
	rows = len(array)
	columns = len(array[0])
	transposed = [[None] * rows for _ in range(columns)]
	for i, row in enumerate(array):
		for j, value in enumerate(row):
			try:
				transposed[j]
			except:
				raise ValueError("Array is not homologous")
			transposed[j][i] = value		

	return transposed

def vectorAdd(vector1, vector2):
	if len(vector1) != len(vector2):
		raise ValueError(f"Shape error, Cannot add as vectors are not the same length")

	for i, v in enumerate(vector1):
		vector1[i] += vector2[i]
	return vector1

def matrixAdd(matrix1, matrix2):
	if len(matrix1) != len(matrix2) or len(matrix1[0]) != len(matrix2[0]):
		raise ValueError(f"Shape error, Cannot add ({len(matrix1)}x{len(matrix1[0])}) by ({len(matrix2)}x{len(matrix2[0])})") 


	resultMatrix = [[None] * len(matrix1[0]) for _ in range(len(matrix1))]
	for i, row in enumerate(resultMatrix):
		for j, value in enumerate(row):
			resultMatrix[i][j] = matrix1[i][j] + matrix2[i][j]
	return resultMatrix

def matrixMultiply(matrix1, matrix2):
	if len(matrix1[0]) != len(matrix2):
		raise ValueError(f"Shape error, Cannot multiply ({len(matrix1)}x{len(matrix1[0])}) by ({len(matrix2)}x{len(matrix2[0])})") 

	resultMatrix = []

	for row in matrix1:
		resultRow = []
		
		for column in transpose(matrix2):
			value = dotProduct(row, column)
			resultRow.append(value)

		resultMatrix.append(resultRow)	
	return resultMatrix

def ReLU(matrix):
    return [[max(0, x) for x in row] for row in matrix]

def softmax(matrix):
	result = []
	for vector in matrix:
		maximum = max(vector)

		exponentials = [math.e**(x - maximum) for x in vector]
		total = sum(exponentials)
	    
		result.append([exponential / total for exponential in exponentials])
	return result

def catergoricalCrossEntropy(yPredicted, yTrue):
	samples = len(yPredicted)
	clippedPredictions = clip(yPredicted, 1e-7, 1 - 1e-7) 

	totalLoss = 0

	#print(f"number of samples {samples} and number of true values {len(yTrue)}")
	for trueIndex, predictions in zip(yTrue, clippedPredictions):
		totalLoss -= math.log(predictions[trueIndex])

	return totalLoss/samples
	
#-------------------------
#--------CLASSES----------
#-------------------------
class Layer:
	def __init__(self, weights, biases, activationFunction):
		self.weights = weights
		self.biases = biases
		self.activationFunction = activationFunction
		self.weightedOutput = []
		self.activatedOutput = []
		

	def forward(self, inputs):
		self.weightedOutput = matrixMultiply(inputs, self.weights)

		self.weightedOutput = addBiases(self.weightedOutput, self.biases)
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
			inputs =  layer.activatedOutput

	def calculateLoss(self):
		outputLayer = self.layers[-1]
		self.loss = self.lossFunction(outputLayer.activatedOutput, y)

originalWeights = [[-0.3, 0.3, 0.12], [0.2, 0.1, 0.15]]
originalBiases = [0.5, 0.5, -0.1]

myNetwork = Network(catergoricalCrossEntropy)
myNetwork.addLayer(Layer(originalWeights, originalBiases, softmax))



firstLayer = myNetwork.layers[0]
lowestLoss = 9999
bestWeights = copy.deepcopy(firstLayer.weights)
bestBiases = copy.deepcopy(firstLayer.biases)

lossHistory = []
iterationHistory = []

for iteration in range(10000):

	#adjust weights and biases by some random amount
	weightMutation = noiseMatrix(2,3, 0.05)
	biasMutation = noiseMatrix(1,3, 0.05)[0] #noiseMatrix returns [[1,2,3]], the 0th index returns flat list of biases
	firstLayer.weights = matrixAdd(firstLayer.weights, weightMutation)
	firstLayer.biases = vectorAdd(firstLayer.biases, biasMutation)

	#make prediction, calculate loss
	myNetwork.forward(X)
	myNetwork.calculateLoss()

	#if loss improves, then the mutations become permanent, otherwise they return to original weights and biases
	if myNetwork.loss < lowestLoss:	
		if lowestLoss < 10:
			lossHistory.append(lowestLoss)
			iterationHistory.append(iteration)
		#print('new set of weights found, iteration:', iteration, 
			#'loss:', myNetwork.loss)
		bestWeights = copy.deepcopy(firstLayer.weights)
		bestBiases = copy.deepcopy(firstLayer.biases)
		lowestLoss = myNetwork.loss
	else:
		firstLayer.weights = copy.deepcopy(bestWeights)
		firstLayer.biases = copy.deepcopy(bestBiases)

#print("\n \n \n")
#print("------------------------")
#print("best weights: ",bestWeights, "\n")
#print("best biases", bestBiases, "\n")

#print("\n \n \n")
#print("------------------------")
#print("original weights: ",originalWeights, "\n")
#print("original biases", originalBiases, "\n")


plt.plot(iterationHistory, lossHistory)

plt.xlabel("Training Iteration")
plt.ylabel("Categorical Cross-Entropy Loss")
plt.title("Neural Network Training Progress")

myNetwork.forward([[15,15]])
predictions = myNetwork.layers[-1].activatedOutput
max_index = predictions[0].index(max(predictions[0]))

lookup = ["Normal Operation", "Under heavy load", "High risk of failure"]
print(lookup[max_index])

#plt.grid(True)
#plt.show()

