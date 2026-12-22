"""
Method: DLD (deep learning of diffeomorphisms; `dl` in the names).

The reparametrization of one curve onto another is found by training a residual network of sine series.

    distance.py       the distance between two motions (the entry point)
    optimal_phi.py    the search for phi, with the coarse-to-fine smoothing
    qtable.py         the SRVT of a recorded motion as a function of time
    layers.py, layerbase.py, networks.py    the network
    loss.py, reparametrize.py, derivatives.py, logger.py, utils.py    the loss and the training

The files that are adapted from funcshape (GPL-3.0) say so at the top.
"""
