import numpy as np


def G_piecewise(x, y, d, a=-1.0, b=1.0):
    k = 1/np.sqrt(d)
    den = np.sqrt(d)*np.sinh(k*(b-a))
    left  = np.sinh(k*(x-a))*np.sinh(k*(b-y))/den   # x < y
    right = np.sinh(k*(y-a))*np.sinh(k*(b-x))/den   # x >= y
    return np.where(x < y, left, right)



if __name__ == "__main__":

    nSteps = 5
    x = np.linspace(-1, 1, nSteps)
    X, Y = np.meshgrid(x, x)
    G = G_piecewise(X,Y , d=1.0)
    print(G)
    print(G[0,:], G[-1,:])   # rows x=a, x=b
    print(G[:,0], G[:,-1])   # columns y=a, y=b
