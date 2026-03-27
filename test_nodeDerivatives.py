import helperFncs as hf
import userFncs as uf
import backpropCG as bp
import numpy as np

def test_Du4():
  assert(hf.AlmostEqual(uf.Du4([0],0), 1, 3))
  assert(hf.AlmostEqual(uf.Du4([0],1), 0, 3))
  assert(hf.AlmostEqual(uf.Du4([np.pi/2],0), 0, 3))

def test_Du6():
  assert(hf.AlmostEqual(uf.Du6([2,3],0), 4, 3))
  assert(hf.AlmostEqual(uf.Du6([2,3],1), 6, 3))
  assert(hf.AlmostEqual(uf.Du6([2,3],2), 0, 3))
# Get