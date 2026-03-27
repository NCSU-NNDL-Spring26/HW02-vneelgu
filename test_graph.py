import helperFncs as hf
import userFncs as uf
import backpropCG as bp
import numpy as np

def test_node0Parents():
  cf = uf.defineCG()
  assert(cf.get_parents(0)==[])

def test_node1Parents():
  cf = uf.defineCG()
  assert(cf.get_parents(1)==[])

def test_node2Parents():
  cf = uf.defineCG()
  assert(cf.get_parents(2)==[0,1])

def test_node3Parents():
  cf = uf.defineCG()
  assert(cf.get_parents(3)==[2])

def test_node4Parents():
  cf = uf.defineCG()
  assert(cf.get_parents(4)==[2])

def test_node5Parents():
  cf = uf.defineCG()
  assert(cf.get_parents(5)==[3])

def test_node6Parents():
  cf = uf.defineCG()
  assert(cf.get_parents(6)==[4,5])

# Get