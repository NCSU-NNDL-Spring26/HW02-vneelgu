import helperFncs as hf
import numpy as np

def forwardProp(cg, uFncs, uInputs):
    """
    Performs forward propagation through the computational graph.

    Args:
        cg: An instance of the Graph class representing the computational graph.
        uFncs: A dictionary mapping node indices to their corresponding user-defined functions.
        uInputs: A list indicating the values for the input nodes.
    Returns:
        A list of computed values for each node in the computational graph.
    """

    # Get the total number of nodes in the graph
    noNodes = cg.get_noNodes()

    # Initialize a list of all values on the 
    uVals = np.zeros(noNodes)

    # Copying the input values to the corresponding nodes
    uVals[0:len(uInputs)] = uInputs

    # Perform forward propagation in topological order
    for i in range(len(uInputs), noNodes):
        uVals[i] = uFncs[i]([uVals[j] for j in cg.get_parents(i)])

    return uVals



def backProp(cg, DuFncs, uVals):
    """
    Performs backpropagation through the computational graph to compute gradients.

    Args:
        cg: An instance of the Graph class representing the computational graph.
        DuFncs: A dictionary mapping node indices to their corresponding user-defined derivative functions.
        uVals: A list of computed values for each node in the computational graph obtained from forward propagation.
    Returns:
        A list of gradients for each node in the computational graph.
    """

    noNodes = cg.get_noNodes()

    BList = np.zeros(noNodes)
    BList[noNodes-1] = 1

    ### <--- START OF YOUR CODE
    BList[0] = 0
    ### END OF YOUR CODE --->

    return BList
