import helperFncs as hf
import userFncs as uf
import backpropCG as bp
import numpy as np

def test_u2():
  assert(uf.u2([1,2])==2)
  assert(uf.u2([3,4])==12)

def test_u6():
  assert(uf.u6([1,2])==5)
  assert(uf.u6([3,4])==25)
# Get