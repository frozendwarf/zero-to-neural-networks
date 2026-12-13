#NNFS-11-Backpropogation2

#I can't lie I still find it complicated so I'm just going to see if I can do it myself

import numpy as np

inputs = np.array([0.4, -0.5, 1])

#3 to 2 neurons
weights = np.array([[0.5, 0.25, 0.4],
		   			[0.75, 0.6, -0.4]])

biases = np.array([1, 2])


#forward
output = np.dot(inputs, weights.T) + biases
activatedOutput = np.maximum(0, output)
print("activated output: ", activatedOutput)

#backward
dvalues = np.array([1,1])

drelu[output <= 0] = 0

print("derivative of relu and gradient", drelu)

dinputs = np.dot(drelu, weights)
print("sensitivity of inputs: ", dinputs)

dbiases = dvalues.copy()
print("sensitivity of biases: ", dbiases)  

dweights = np.outer(drelu, inputs)
print("sensitivity of weights:\n", dweights)

print("\n \n")

print("most sensitive input:", np.argmax(dinputs))
print("most sensitive weight:", np.argmax(dweights[0]))
