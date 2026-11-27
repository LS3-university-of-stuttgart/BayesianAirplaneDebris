import numpy as np

import sys
sys.path.append(sys.path[0])

from Basis.debrisPiece import DebrisPiece
from Basis.modelConstants import C as MODEL


def rejectionSampling(rng, parameters, terminal=False):
    '''
    Not in use
    '''
    piecesList = []
    debrisTotalMass = 0

    # Generate pieces until the total mass is reached
    while debrisTotalMass < 0.9 * parameters.planeMass and len(piecesList) < parameters.numberOfPieces:
        newPiece = DebrisPiece(rng, parameters)
        if debrisTotalMass + newPiece.mass <= parameters.planeMass:
            piecesList.append(newPiece)
            debrisTotalMass += newPiece.mass
    
    # Delete a random piece and redraw another one until the total mass and the number of pieces are within the desired limits
    mass_it_counter = 0
    k = -0.00177759 * parameters.b ** 2 + 0.04080080 * parameters.b + 0.01139287
    factor = (parameters.L_max ** k - parameters.minDebris ** k) / (parameters.L_max ** k - 0.01 ** k) 
    #old_factor = (2.4605 - parameters.minDebris ** 0.2947) / 2.2035
    
    while len(piecesList) < 0.95 * parameters.numberOfPieces or len(piecesList) > 1.05 * parameters.numberOfPieces or debrisTotalMass > parameters.planeMass or debrisTotalMass < 0.8 * factor * parameters.planeMass:
        if len(piecesList) > 1.05 * parameters.numberOfPieces:
            poppiece = piecesList.pop(rng.integers(len(piecesList)))
            debrisTotalMass -= poppiece.mass
        elif len(piecesList) < 0.95 * parameters.numberOfPieces:
            newPiece = DebrisPiece(rng, parameters)
            piecesList.append(newPiece)
            debrisTotalMass += newPiece.mass
        elif debrisTotalMass > parameters.planeMass or debrisTotalMass < 0.8 * parameters.planeMass:
            mass_it_counter += 1
            poppiece = piecesList.pop(rng.integers(len(piecesList)))
            debrisTotalMass -= poppiece.mass
            newPiece = DebrisPiece(rng, parameters)
            if debrisTotalMass + newPiece.mass <= parameters.planeMass:
                piecesList.append(newPiece)
                debrisTotalMass += newPiece.mass
        if mass_it_counter > 10:
            if terminal:
                break
            else:
                piecesList = rejectionSampling(rng, parameters, True)
                break

    return piecesList


def conserveMomentum(piecesList, parameters, debrisMomentum):
    ''' 
    Adjusts the velocities of debris pieces to conserve momentum.

    Args:
        piecesList (list): List of debris pieces.
        parameters (object): Object containing parameters including planeMomentum and planeMass.
        debrisMomentum (numpy array): Array to store the total momentum of the debris cloud.
    Returns:
        debrisMomentum (numpy array): Updated total momentum of the debris cloud.
        piecesList (list): List of debris pieces with adjusted velocities.
    '''
    debrisMomentum[0]  = sum(piece.mass * piece.vel[0] for piece in piecesList)
    debrisMomentum[1]  = sum(piece.mass * piece.vel[1] for piece in piecesList)
    debrisMomentum[2]  = sum(piece.mass * piece.vel[2] for piece in piecesList)    
    deltaV = (parameters.planeMomentum - debrisMomentum)/parameters.planeMass

    for piece in piecesList:
        piece.vel += deltaV       
    
    return debrisMomentum, piecesList 


def removeXPercentPieces(rng, piecesList, parameters, x=10):
    '''
    Remove pieces with mass greater than x% of the plane mass.
    
    Args:
        rng (numpy random generator): Random number generator.
        piecesList (list): List of debris pieces.
        parameters (object): Object containing parameters including planeMass.
        x (float): Percentage threshold for mass removal.
    Returns:
        piecesList (list): Updated list of debris pieces.
    '''

    while any(piece.mass > x/100 * parameters.planeMass for piece in piecesList):
        for piece in piecesList:
            if piece.mass > x/100 * parameters.planeMass:
                piecesList.remove(piece)
                proposed_new_piece = DebrisPiece(rng, parameters)
                while proposed_new_piece.mass > x/100 * parameters.planeMass:
                    proposed_new_piece = DebrisPiece(rng, parameters)
                piecesList.append(proposed_new_piece)

    return piecesList


def scaleMasses(piecesList, parameters, factor = 1):
    '''
    Scale the masses of debris pieces to ensure total mass conservation.

    Args:
        piecesList (list): List of debris pieces.
        parameters (object): Object containing parameters including planeMass.
        factor (float): Scaling factor for mass adjustment.
    Returns:
        piecesList (list): Updated list of debris pieces with scaled masses.
        debrisTotalMass (float): Total mass of the debris cloud after scaling.
    '''

    debrisTotalMass = sum(piece.mass for piece in piecesList)
    scaleFactor = debrisTotalMass / (factor * parameters.planeMass)
    for piece in piecesList:
        piece.mass /= scaleFactor
        piece.AM_ratio = piece.Ac / piece.mass
    debrisTotalMass = sum(piece.mass for piece in piecesList)
    return piecesList, debrisTotalMass


def generateVel(rng, AM_ratio):
    '''
    Generate velocity vectors for debris pieces based on their area-to-mass ratio.

    Args:
        rng (numpy random generator): Random number generator.
        AM_ratio (float): Area-to-mass ratio of the debris piece.

    Returns:
        numpy.ndarray: Velocity vector for the debris piece.
    '''
    
    chi = np.log10(AM_ratio)
    mu = MODEL['dv_slope'] * chi + MODEL['dv_intercept']
    sigma = MODEL['dv_sigma']

    velMag = 10 ** rng.normal(mu, sigma)

    u = rng.uniform(-1, 1)
    theta = rng.uniform(0, 2 * np.pi)

    velVec = np.array([
        velMag * np.cos(theta) * (1 - u ** 2) ** (1 / 2),
        velMag * np.sin(theta) * (1 - u ** 2) ** (1 / 2),
        velMag * u
    ])
    return velVec

def generatePenDis(rng, piece, minMass, maxMass, minP, maxP, devP):
    '''
    Generate penetration distance for a debris piece based on its mass.

    Args:
        rng (numpy random generator): Random number generator.
        piece (DebrisPiece): Debris piece object.
        minMass (float): Minimum mass of debris pieces.
        maxMass (float): Maximum mass of debris pieces.
        minP (float): Minimum penetration distance.
        maxP (float): Maximum penetration distance.
        devP (float): Standard deviation for penetration distance.
    Returns:
        float: Penetration distance for the debris piece.
    '''

    if maxMass == minMass:
        # If all pieces have the same mass, use the average penetration distance
        mean = lambda x: maxP
    else:   
        mean = lambda x: (minP - maxP) / (maxMass - minMass) * (x - minMass) + minP
    pen_val = rng.normal(mean(piece.mass), devP)
    return max(pen_val, 0)  # Ensure penetration distance is non-negative
