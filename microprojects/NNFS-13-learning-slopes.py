'''
import math

def slope(f, x):
	h = 0.00001
	return (f(x+h)-f(x))/h

def check(name, got, want):
	ok = got is not None and abs(got-want) < 0.001
	print(name, "PASS" if ok else  f"FAIL,  got {got}")
	print(got)

check("square", slope(lambda x: x*x, 3), 6)
check("line", slope(lambda x: 3*x + 1, 10), 3)
check("sine", slope(math.sin, 0), 1)
'''

'''
def slope(f, x):
    h = 0.00001
    return (f(x+h) - f(x-h)) / (2*h)

def descend(f, x, lr, steps):
	
	for i in range(steps):
		change = slope(f,x)
		change *= lr
		x -= change
		print(x)
    # repeat `steps` times: move x downhill, and print x
    # then return x
	return x

def loss(x):
    return (x - 7)**2

result = descend(loss, 0, 0.1, 100)
print("PASS" if result is not None and abs(result - 7) < 0.001 else f"FAIL, got {result}")
'''

def slope(f, x):
    h = 0.00001
    return (f(x+h) - f(x-h)) / (2*h)

xs = [0, 1, 2, 3]
ys = [1, 3, 5, 7]

def loss(w, b):
    total = 0
    for x, y in zip(xs, ys):
        total += (w*x + b - y)**2
    return total / len(xs)

def fit_line(lr, steps):
    w = 0
    b = 0
    # each step:
    #   find the slope for w (keeping b still)
    #   find the slope for b (keeping w still)
    #   then update both
    return w, b

w, b = fit_line(0.05, 2000)
print(w, b)
print("PASS" if abs(w - 2) < 0.01 and abs(b - 1) < 0.01 else "FAIL")