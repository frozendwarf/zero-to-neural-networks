#NNFS - 10 - derivatives
import numpy as np 
import matplotlib.pyplot as plt 

import nnfs
from nnfs.datasets import vertical_data
nnfs.init()

def f(x):
	return 2*x**2

x = np.arange(0, 5, 0.001)
y = f(x)
plt.plot(x,y)

colors = ['k', 'g', 'r', 'b', 'c']

p2_delta = 0.0001
x1 = 3
x2 = x1+p2_delta

y1 = f(x1)
y2 = f(x2)

approxDerivative = (y2-y1)/(x2-x1)
b = y2 - approxDerivative*x2

def approxTangentLine(x, approxDerivative):
	return approxDerivative*x + b

for i in range(5):
	p2_delta = 0.0001
	x1 = i
	x2 = x1+p2_delta

	y1 = f(x1)
	y2 = f(x2)

	print((x1,y1), (x2,y2))
	approxDerivative  = (y2-y1)/(x2-x1)
	b = y2-(approxDerivative*x2)

	to_plot = [x1-0.9, x1, x1+0.9]

	plt.scatter(x1, y1, c=colors[i])
	plt.plot([point for point in to_plot], 
		[approxTangentLine(point, approxDerivative) for point in to_plot],
		c=colors[i])
	print('Approximate derivative for f(x)',f'where x = {x1} is {approxDerivative}')
plt.show()