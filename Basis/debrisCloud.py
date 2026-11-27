from HFs.debrisCloudHFs import *


class DebrisCloud:
    '''Summary:

    Class' method are for ensuring conservation of the three quantities, 
    as well as assigning velocity and penetration distance to pieces.

    Methods:
        generatePieces:         Generate a number of pieces according to the calcualted 
                                number in 'parameters'
        conserveMass:           Ensure the equality between the plane mass and total pieces' mass
        assignVelAndPen:        Assign a velocity and penetration distance 
        pseudoConserveKEandP:   Conserve the energy and momentum up to ratio phi and sqrt(phi) of
                                the initial amount, respectively.

    Attributes (Obvious attributes are not clarified):
        debrisKE:           A piece's length
        debrisMomentum:     Sum of all pieces' momentum
        debrisTotalMass:    Total mass of all pieces
        piecesList:         A list storing all pieces
    '''
    
    def __init__(self, rng, parameters):
        '''
        Initialize the DebrisCloud object.

        Args:
            rng: Random number generator instance.
            parameters: Simulation parameters.
        '''

        self.rng                = rng
        self.parameters         = parameters
        self.iterationCounter   = 0

        self.generatePieces()
        
        self.debrisKE           = None
        self.debrisMomentum     = np.zeros(3)
        self.debrisTotalMass    = sum(piece.mass for piece in self.piecesList)

        self.conserveMass()
        
        self.assignVelAndPen()
        self.pseudoConserveKE()

        self.parameters.numberOfPieces = len(self.piecesList)


    def generatePieces(self):
        '''
        Generate debris pieces based on the selected mode.
        '''
        self.piecesList = [DebrisPiece(self.rng, self.parameters) for _ in range(self.parameters.numberOfPieces)]  


    def conserveMass(self):
        '''
        Ensure the equality between the plane mass and total pieces' mass: redraw pieces above 10 %
        of the plane mass, then scale all masses so that they sum to the plane mass.
        '''
        self.piecesList = removeXPercentPieces(self.rng, self.piecesList, self.parameters, x=10)
        self.piecesList, self.debrisTotalMass = scaleMasses(self.piecesList, self.parameters)


    def assignVelAndPen(self):
        '''
        The velocity and area-to-mass ration can only be calculated once the pieces' total mass is conserved and scaled
        '''
        
        maxMass = max(piece.mass for piece in self.piecesList)
        minMass = min(piece.mass for piece in self.piecesList)
        minP    = self.parameters.minP
        maxP    = self.parameters.maxP
        devP    = self.parameters.devP
        for piece in self.piecesList:
            piece.vel           = generateVel(self.rng, piece.AM_ratio)
            piece.penDistance   = generatePenDis(self.rng, piece, minMass, maxMass, minP, maxP, devP)
            

    def pseudoConserveKE(self):
        '''
        Conserve the energy up to a ratio phi, momentum conservation is run once to incorporate the aircraft's initial velocity in the debris pieces
        '''

        # Run momentum conservation once to ensure the aircraft momentum is included
        self.debrisMomentum, self.piecesList = conserveMomentum(self.piecesList, self.parameters, self.debrisMomentum)

        # Run velocity scaling for energy conservation
        self.debrisKE = sum(0.5 * piece.mass * np.linalg.norm(piece.vel)**2 for piece in self.piecesList)
        KE_diff = self.parameters.planeKE * self.parameters.phi - self.debrisKE
        KE_factor = KE_diff / (self.parameters.planeKE * self.parameters.phi)

        for piece in self.piecesList:
            piece.vel = piece.vel / np.sqrt(1 - KE_factor)