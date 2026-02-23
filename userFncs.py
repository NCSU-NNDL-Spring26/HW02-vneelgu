import helperFncs as hf
import numpy as np

def defineCG():

    cg = hf.Graph()
  
    ### <--- START OF YOUR CODE
    cg.add_edge(0,2)
    ### END OF YOUR CODE --->

    return cg

def u2(vars):
    ### <--- START OF YOUR CODE
    val = 0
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
    val = 0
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
    val = 0
    ### END OF YOUR CODE --->
    
    return val
