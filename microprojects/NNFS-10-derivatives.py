#NNFS - 10 - derivatives
import numpy as np 
import matplotlib.pyplot as plt 

import nnfs
from nnfs.datasets import vertical_data
nnfs.init()

def f(x):
	return 2*x
x = np.array(range(5))
y = f(x)

print(x,y)

plt.plot(x,y)
plt.show()
