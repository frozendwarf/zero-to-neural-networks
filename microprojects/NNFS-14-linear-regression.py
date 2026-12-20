#I did NOT make this, thanks claude  

import random
import numpy as np 
import csv, io, urllib.request
import matplotlib.pyplot as plt 

url = "https://raw.githubusercontent.com/ajduberstein/geo_datasets/master/housing.csv"

text = urllib.request.urlopen(url).read().decode()
rows = list(csv.DictReader(io.StringIO(text)))

xs = [float(r["mrt_distance"]) / 1000 for r in rows]   # km
ys = [float(r["price_per_unit_area"]) for r in rows]

plt.xlabel("Distance in km")
plt.ylabel("price per unit area")

plt.scatter(xs, ys, s=10)

#x = np.linspace(0, 10, 100)
#plt.plot(x,2*x+1)


#model  
#	1.	calculate  forward  pass and loss
#	2.  adjust  weight and bias by loss*learning rate
#   3. plt.show each time  weight  and bias change

weight = 2*random.random()-1
bias = 2*random.random()-1
learning_rate = 0.2

def loss(w, b):
    total = 0
    for x, y in zip(xs, ys):
        prediction = w*x + b              
        total += (prediction - y)**2      
    return total / len(xs)

line_x = np.linspace(0, 6.5, 100)
line, = plt.plot(line_x, weight*line_x + bias, color="red")
h = 0.00001
	
for generation in range(100):
    weight_slope = 0
    bias_slope = 0

    for x, y in zip(xs, ys):
        error = (weight*x + bias) - y      # prediction - actual
        weight_slope += 2 * error * x
        bias_slope += 2 * error

    weight_slope /= len(xs)                # average over all houses
    bias_slope /= len(xs)

    weight -= learning_rate * weight_slope
    bias -= learning_rate * bias_slope

    line.set_ydata(weight*line_x + bias)  # move the existing line
    plt.title(f"Step {generation}, loss {loss(weight, bias):.1f}")
    plt.pause(0.05)                       # redraw, then carry on

plt.show()
