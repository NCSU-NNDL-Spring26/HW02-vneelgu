import helperFncs as hf
import userFncs as uf
import backpropCG as bp
import numpy as np

def D0(x,y):
  return -2*np.power(hf.sigmoid(np.cos(x*y)),2)*(1-hf.sigmoid(np.cos(x*y)))*np.sin(x*y)*y + 2*np.sin(x*y)*np.cos(x*y)*y

def D1(x,y):
  return -2*np.power(hf.sigmoid(np.cos(x*y)),2)*(1-hf.sigmoid(np.cos(x*y)))*np.sin(x*y)*x + 2*np.sin(x*y)*np.cos(x*y)*x


def test_FirstTest():
  # Returning the user specified graph
  cg = uf.defineCG()
  
  # Defining the list of functions in a dictionary
  uFncs = {2: uf.u2, 3: uf.u3, 4: uf.u4, 5: uf.u5, 6: uf.u6}
  
  # Defining the list of derivaties of the functions in a dictionary
  DuFncs = {2: uf.Du2, 3: uf.Du3, 4: uf.Du4, 5: uf.Du5, 6: uf.Du6}

  # Defining the input to the graph
  uInput = [1, 2]

  # Performing forward propagation and backpropgation
  uVals = bp.forwardProp(cg, uFncs, uInput)
  BList = bp.backProp(cg, DuFncs, uVals)

  assert(hf.AlmostEqual(BList[0], D0(uInput[0], uInput[1]),6))
  assert(hf.AlmostEqual(BList[1], D1(uInput[0], uInput[1]),6))


def test_SecondTest():
  # Returning the user specified graph
  cg = uf.defineCG()
  
  # Defining the list of functions in a dictionary
  uFncs = {2: uf.u2, 3: uf.u3, 4: uf.u4, 5: uf.u5, 6: uf.u6}
  
  # Defining the list of derivaties of the functions in a dictionary
  DuFncs = {2: uf.Du2, 3: uf.Du3, 4: uf.Du4, 5: uf.Du5, 6: uf.Du6}

  # Defining the input to the graph
  uInput = [2, 3]

  # Performing forward propagation and backpropgation
  uVals = bp.forwardProp(cg, uFncs, uInput)
  BList = bp.backProp(cg, DuFncs, uVals)

  assert(hf.AlmostEqual(BList[0], D0(uInput[0], uInput[1]),6))
  assert(hf.AlmostEqual(BList[1], D1(uInput[0], uInput[1]),6))

  # Get

