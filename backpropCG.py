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
    
    # Start backpropagation from the output node (last node)
    # The derivative of the output with respect to itself is 1
    BList[N-1] = 1
    
    # Traverse nodes in reverse topological order (from N-1 down to 0)
    for node in range(N-1, -1, -1):
        # Get children of current node (nodes that depend on this node)
        children = cg.get_children(node)
        
        # For each child, accumulate the gradient contribution
        for child in children:
            # Get parent nodes of the child
            parents = cg.get_parents(child)
            
            # Find which input index this node corresponds to in the child's function
            parent_index = list(parents).index(node)
            
            # Get values of all parent nodes for this child
            parent_vals = [uVals[p] for p in parents]
            
            # Compute derivative of child with respect to this parent
            # DuFncs[child] is the derivative function for node 'child'
            # parent_index indicates which input we're taking derivative with respect to
            local_derivative = DuFncs[child](parent_vals, parent_index)
            
            # Chain rule: multiply local derivative by backpropagated gradient from child
            BList[node] += BList[child] * local_derivative
    
    ### END OF YOUR CODE --->
    return BList
