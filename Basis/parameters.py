import sys
sys.path.append(sys.path[0])

import numpy    as np

from Basis.modelConstants import C as MODEL


class Parameters:
    '''Summary:

    The simulation parameters are stored in one object, those include KE, 
    momentum, number of debris pieces, topology, etc..

    Methods:
        addReference:               Add a refererence crash for inference
        modelVariability:           Import the model's variability distributions
        caseSpecificDistributions:  Adapt the variability distributions to the reference crash
        setters:                    Set the inference parameters values

    Attributes (Obvious attributes are not clarified):
        ptCloud:        The crash environemnt stored as a point cloud
        crashDataMH:    Mass, distance, x-, and y- coordinates for synthetic crash
        SBase:          Summary statistics vector
        KDTree:         Search tree of the geometrical points
        distributions:  Variability distributions
        maxPDFValue:    Modal PDF value for variability distributions
        shiftingFactor: Amount of shift to match variability distributions to specific crash
    '''
    
    def __init__(self, planeMass, planeVel, course, sinkRate,
                 planeLen, minDebris, c, b,
                 minP, maxP, devP, phi,
                 impactLoc, lowestPoint, highestPoint):

        self.planeVel       = planeVel
        self.sinkRate       = sinkRate
        self.tangentialVel  = (self.planeVel ** 2 - self.sinkRate ** 2) ** 0.5
        self.course         = course
        self.planeVelVec    = np.array([
            np.sin(np.radians(course)) * self.tangentialVel,
            np.cos(np.radians(course)) * self.tangentialVel,
            -self.sinkRate
        ])

        self.planeMass      = planeMass
        self.planeKE        = 0.5*planeMass*planeVel**2
        self.planeMomentum  = planeMass*self.planeVelVec

        s                               = 2.2138e-5
        self.minDebris, self.L_max      = minDebris, planeLen
        self.numberOfPieces             = round(s*(planeMass * planeVel) ** 0.75 * minDebris ** -MODEL['length_exponent'])
        self.minP, self.maxP, self.devP = minP, maxP, devP
        self.phi, self.psi              = phi, np.sqrt(phi)  
        self.c, self.b                  = c, b
        
        self.impactLoc      = impactLoc
        self.lowestPoint    = lowestPoint
        self.highestPoint   = highestPoint


    def printParameters(self):
        # return the parameters as a dictionary
        return {
            'planeVel': self.planeVel,
            'sinkRate': self.sinkRate,
            'course': self.course,
            'planeMass': self.planeMass,
            'minDebris': self.minDebris,
            'numberOfPieces': self.numberOfPieces,
            'minP': self.minP,
            'maxP': self.maxP,
            'devP': self.devP,
            'phi': self.phi,
            'c': self.c,
            'b': self.b,
            'impactLoc': self.impactLoc,
            'lowestPoint': self.lowestPoint,
            'highestPoint': self.highestPoint
        }

    def set_bAndc(self, b=None, c=None):
        # assign chosen values
        self.c = c
        self.b = b 


    def set_phi(self, phi=None):
        # assign chosen values
        self.phi    = phi
        self.psi    = np.sqrt(phi)  

        # note: no parameter is explicitly affected by phi. 
        # Instead, phi is involved in the (pseudo)conservation of KE and P 


    def set_sinkRate(self, sinkRate=None):
        # ensuring that sinkRate is negative
        if sinkRate > 0:
            self.sinkRate = -1 * sinkRate
        else:
            self.sinkRate = sinkRate

        # ensuring that the sinkrate is lower than the plane velocity
        if abs(self.sinkRate) > self.planeVel:
            self.sinkRate = -1 * self.planeVel
        
        # calculating related parameters
        self.tangentialVel  = (self.planeVel ** 2 - self.sinkRate ** 2) ** 0.5
        self.planeVelVec    = np.array([
            np.sin(np.radians(self.course)) * self.tangentialVel,
            np.cos(np.radians(self.course)) * self.tangentialVel,
            -self.sinkRate
        ])
        self.planeMomentum = self.planeMass * self.planeVelVec

    def set_course(self, course=None):
        # ensuring that the course is in the range [0, 360]
        # calculating related parameters
        self.course         = (360 + course) % 360
        self.planeVelVec    = np.array([
            np.sin(np.radians(course)) * self.tangentialVel,
            np.cos(np.radians(course)) * self.tangentialVel,
            -self.sinkRate
        ])
        self.planeMomentum = self.planeMass * self.planeVelVec


    def set_planeVel(self, planeVel=None):
        # assign chosen values
        self.planeVel = planeVel

        # ensuring that the sinkrate is lower than the plane velocity
        if abs(self.sinkRate) > self.planeVel:
            self.sinkRate = -1 * self.planeVel
            
        # calculating related parameters
        self.tangentialVel = (self.planeVel ** 2 - self.sinkRate ** 2) ** 0.5
        self.planeVelVec = np.array([
            np.sin(np.radians(self.course)) * self.tangentialVel,
            np.cos(np.radians(self.course)) * self.tangentialVel,
            -self.sinkRate
        ])
        self.planeKE = 0.5 * self.planeMass * self.planeVel ** 2
        self.planeMomentum = self.planeMass * self.planeVelVec

        s = 2.2138e-5
        self.numberOfPieces = round(s * (self.planeMass * self.planeVel) ** 0.75 * self.minDebris ** -MODEL['length_exponent'])
