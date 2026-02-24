import helperFncs as hf
import numpy as np

def defineCG():

    cg = hf.Graph()
  
    ### <--- START OF YOUR CODE
    # Building the computational graph following the topology:
    # u0 = x, u1 = y
    # u2 = u0 * u1 (depends on u0, u1)
    # u3 = cos(u2) (depends on u2)
    # u4 = sin(u2) (depends on u2)
    # u5 = sigma(u3) (depends on u3)
    # u6 = u4^2 + u5^2 (depends on u4, u5)
    
    cg.add_edge(0, 2)  # u0 -> u2
    cg.add_edge(1, 2)  # u1 -> u2
    cg.add_edge(2, 3)  # u2 -> u3
    cg.add_edge(2, 4)  # u2 -> u4
    cg.add_edge(3, 5)  # u3 -> u5
    cg.add_edge(4, 6)  # u4 -> u6
    cg.add_edge(5, 6)  # u5 -> u6
    ### END OF YOUR CODE --->

    return cg

def u2(vars):
    ### <--- START OF YOUR CODE
    # u2 = u0 * u1 (product of inputs)
    val = vars[0] * vars[1]
    ### END OF YOUR CODE --->

    return val

def u3(vars):
    val = np.cos(vars[0])
    return val

def u4(vars):
    val = np.sin(vars[0])
    return val

def u5(vars):
    val = hf.sigmoid(vars[0])
    return val

def u6(vars):
    ### <--- START OF YOUR CODE
    # u6 = u4^2 + u5^2
    val = vars[0]**2 + vars[1]**2
    ### END OF YOUR CODE --->

    return val

def Du2(vars,ii):
    if(ii == 0):
        val = vars[1]
    elif(ii == 1):
        val = vars[0]
    else:
        val = 0
    return val

def Du3(vars,ii):
    if(ii == 0):
        val = -np.sin(vars[0])
    else:
        val = 0
    return val

def Du4(vars,ii):
    ### <--- START OF YOUR CODE
    # u4 = sin(vars[0])
    # du4/d(vars[0]) = cos(vars[0])
    if(ii == 0):
        val = np.cos(vars[0])
    else:
        val = 0
    ### END OF YOUR CODE --->

    return val

def Du5(vars,ii):
    if(ii == 0):
        val = hf.sigmoid(vars[0]) * (1 - hf.sigmoid(vars[0]))
    else:
        val = 0
    return val

def Du6(vars,ii):
    ### <--- START OF YOUR CODE
    # u6 = vars[0]^2 + vars[1]^2
    # du6/d(vars[0]) = 2*vars[0]
    # du6/d(vars[1]) = 2*vars[1]
    if(ii == 0):
        val = 2 * vars[0]
    elif(ii == 1):
        val = 2 * vars[1]
    else:
        val = 0
    ### END OF YOUR CODE --->
    
    return val