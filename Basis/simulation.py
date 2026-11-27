from Basis.debrisCloud        import DebrisCloud
from HFs.simulationHFs  import *


class Simulation:
    '''Summary:

    Initiating an object of type Simulation automatically creates debris pieces,
    propagates them in the environment and stores their information.  

    Methods:
        createCloud:        Initiate debris cloud object and assign properties to pieces
        detectCollisions:   Calculate pieces' final location
        storeInformation:   Store simulation results in instance variable 'results'

    Attributes:
        parameters:     The simulation parameters
        debrisCloud:    Debris cloud constructed from debris pieces
        results:        Simulation results (length, mass, velocity, final location,
                                            distance from impact point, A/M ratio)
    '''

    def __init__(self, rng, parameters, ptCloud, KDTree, export_path_ex_save, exhaustive_save = False):
        self.rng        = rng
        self.parameters = parameters
        self.ptCloud    = ptCloud
        self.KDTree     = KDTree
        self.export_path_ex_save = export_path_ex_save

        self.createCloud()

        self.detectCollisions(exhaustive_save)
        self.results    = np.zeros((self.parameters.numberOfPieces, 8))

        self.storeInformation()

        # filter out any debris pieces with NaN or inf values
        self.results = self.results[~np.isnan(self.results).any(axis=1)]
        self.results = self.results[~np.isinf(self.results).any(axis=1)]    


    def createCloud(self):
        '''
        Summary: create debris pieces
        '''
        self.debrisCloud = DebrisCloud(self.rng, self.parameters)


    def detectCollisions(self, exhaustive_save=False):
        '''
        Summary: find the debris final location
        '''

        for piece in self.debrisCloud.piecesList:
            try:
                piece.finalLocation = findFinalLocation(piece, self.parameters, self.ptCloud, self.KDTree)
            except Exception as e:
                print(f"Error in detecting collision for piece {piece}: {e}")
                piece.finalLocation = np.array([np.nan, np.nan, np.nan])

        # DEBUG
        if exhaustive_save:
            # get time as unique identifyer
            import time
            now = time.time()
            time_value = now % 86400  # seconds in a day
            timestamp = time.strftime('%H%M%S', time.localtime(time_value)) + f"{int((time_value % 1) * 1000):03d}"
            # save the list of generated debris pieces to a txt including all properties
            with open(self.export_path_ex_save + '_debrisPieces.txt', 'a') as f:
                f.write('# id L Ac Cw mass AM_ratio finX finY finZ distanceFromImpact |vel| velX velY velZ penDistance\n')  
                for idx, piece in enumerate(self.debrisCloud.piecesList):
                    f.write(f'{timestamp} {piece.L} {piece.Ac} {piece.Cw} {piece.mass} {piece.AM_ratio} {piece.finalLocation[0]} {piece.finalLocation[1]} {piece.finalLocation[2]} {np.linalg.norm(piece.finalLocation[:] - self.parameters.impactLoc[:3])} {np.linalg.norm(piece.vel)} {piece.vel[0]} {piece.vel[1]} {piece.vel[2]} {piece.penDistance}\n')


    def storeInformation(self):
        '''
        Summary: summarizing the simulation results
        '''

        # piece number, length, mass, final location
        try:
            for idx, piece in enumerate(self.debrisCloud.piecesList):
                self.results[idx, 0]     = piece.L
                self.results[idx, 1]     = piece.mass
                self.results[idx, 2]     = np.linalg.norm(piece.vel)
                self.results[idx, 3:6]   = piece.finalLocation[:]
                self.results[idx, 6]     = np.linalg.norm(self.results[idx, 3:5] - self.parameters.impactLoc[:2])
                self.results[idx, 7]     = piece.AM_ratio
        except IndexError:
            print("Error: Simulation results could not be stored")
            