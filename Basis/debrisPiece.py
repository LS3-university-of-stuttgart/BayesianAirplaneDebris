from HFs.debrisPieceHFs import *


class DebrisPiece:
    '''Summary:

    A piece is defined as an object of type DebrisPiece, whereby some of its
    properties are assigned upon creation. 

    Methods:
        none

    Attributes (Obvious attributes are not clarified):
        L:              A piece's length
        Ac:             Cross-sectional area
        Cw:             drag coefficient
        mass:           mass
        AM_ration:      Area-to-mass ration
        vel:            Velocity
        penDistance:    penetration distance (distance where no collision occurs)
        finalLocation:  final location
    '''

    def __init__(self, rng, parameters, chosenMass=None):
        self.L      = generate_L(rng, parameters.planeMass, parameters.planeVel, parameters.minDebris, parameters.L_max)
        self.Ac     = generate_Ac(rng, self.L, parameters.c, parameters.b)
        self.Cw     = cw(rng, self.L, self.Ac)

        if chosenMass is None:
            self.AM_ratio   = AM_ratio(rng, self.L, self.Ac)
            self.mass       = mass(self.Ac, self.AM_ratio)
        else:
            self.mass       = chosenMass
            self.AM_ratio   = self.Ac / self.mass

        self.vel            = None
        self.penDistance    = None
        self.finalLocation  = None
