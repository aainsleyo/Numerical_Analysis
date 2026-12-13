import numpy as np
from Greens import G_piecewise


nSteps = 3
a = -1.0
b=1.0
h = (b-a)/nSteps

x = np.linspace(-1.0,1.0,nSteps+1)

X,Y = np.meshgrid(x,x)

G = G_piecewise(X,Y,1.0)


w = h*np.ones(nSteps+1)
w[0] = h/2
w[-1] = h/2

w = np.diag(w)

M = G@w
print(M)