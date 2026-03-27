from collections import defaultdict
import numpy as np

def AlmostEqual(P, Q, digits):
    epsilon = 10 ** -digits
    return np.linalg.norm(P-Q) < epsilon

class Graph:
    """
    A simple directed graph implementation using adjacency lists.
    """

    def __init__(self):
        self.children = defaultdict(set)
        self.parents = defaultdict(set)
    
    def add_edge(self, parent, child):
        """Adds a directed edge from parent to child in the graph."""
        self.children[parent].add(child)
        self.parents[child].add(parent)
    
    def get_children(self, node):
        """Returns a sorted list of children of the given node."""
        return sorted(self.children[node])
    
    def get_parents(self, node):
        """Returns a sorted list of parents of the given node."""
        return sorted(self.parents[node])
    
    def get_noNodes(self):
        """Returns the total number of unique nodes in the graph."""
        return np.max(list(self.parents.keys()))+1


def sigmoid(x):
    """
    The sigmoid function, defined as 1 / (1 + exp(-x)).   

    Args:
        x: A scalar
    Returns:
        The sigmoid of x
    """
    return 1 / (1 + np.exp(-x))

    # Get
