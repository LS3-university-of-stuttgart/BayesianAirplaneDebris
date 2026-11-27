import laspy
import numpy as np
from scipy.spatial import cKDTree
from Basis.parameters import Parameters
from Basis.modelConstants import configure as configure_model_constants
from Basis.simulation import Simulation


def load_points(path):
    '''Terrain point cloud (x, y, z): .npy array or array 'points' of a compressed .npz file'''
    data = np.load(path)
    return data['points'] if str(path).endswith('.npz') else data


def initialize_parameters(settings):
    '''
    Initialize the parameters, point cloud and KDTree based on the options set by the user in the settings object

    Args:
        settings (Settings): Settings object containing all the settings for the simulation
    Returns:
        parameters (Parameters): Parameters object containing all the parameters for the simulation
        ptCloud (np.ndarray): Point cloud of the terrain
        KDTree (cKDTree): KDTree for the point cloud
    '''

    # fixed model constants: defaults, or the optional 'model_constants' entry (stress tests)
    configure_model_constants(settings.settings.get('model_constants'))

    if settings.get('ptCloud direct load'):
        ptCloud = load_points(settings.get('path_ptCloud'))
    else:
        # point cloud of terrain based on LIDAR for Remscheid location
        geometry                    = laspy.read(settings.get('path_laspy'))
        ptCloud                     = np.vstack((geometry.x, geometry.y, geometry.z)).T

    # create a KDTree for the point cloud
    KDTree                      = cKDTree(ptCloud[:, :2])
    # location of impact and lowest point
    settings.set('lowestPoint', np.min(ptCloud[:, 2]))
    settings.set('highestPoint', np.max(ptCloud[:, 2]))

    parameters = Parameters(settings.get('planeMass'), settings.get('planeVel'), settings.get('course'), settings.get('sinkRate'),
                            settings.get('planeLen'), settings.get('minDebris'), settings.get('c'), settings.get('b'),
                            settings.get('minP'), settings.get('maxP'), settings.get('devP'), settings.get('phi'),
                            settings.get('impactLoc'), settings.get('lowestPoint'), settings.get('highestPoint'))

    return parameters, ptCloud, KDTree


def initialize_target(rng, target_parameters, ptCloud, KDTree, export_path_ex_save, debris_ordering, import_pieces=False, import_path='', impactLoc=(0, 0)):
    '''
    Initialize the target for the simulation, either by creating a new target or importing debris pieces from a file

    Args:
        rng (np.random.Generator): Random number generator
        target_parameters (Parameters): Parameters object containing all the parameters for the target
        ptCloud (np.ndarray): Point cloud of the terrain
        KDTree (cKDTree): KDTree for the point cloud
        export_path_ex_save (str): Path for exporting the simulation results if exhaustive save is enabled
        debris_ordering (str): Ordering of the debris pieces ('random', 'distance_sorted', 'mass_sorted', 'mass_sorted_reverse', 'close_biased')
        import_pieces (bool): Whether to import debris pieces from a file
        import_path (str): Path to the file to import debris pieces from
        impactLoc (tuple): Impact location (x, y) for calculating distances when importing debris pieces
    Returns:
        targetDebris (np.ndarray): Array of debris pieces with their mass and distance to impact location and coordinates
    '''

    if not import_pieces:    
        # create a target with the parameters
        target = Simulation(rng, target_parameters, ptCloud, KDTree, export_path_ex_save, False)
        targetDebris = np.array([target.results[:, 1], target.results[:, 6], target.results[:, 3], target.results[:, 4]]).T
    else:
        # import the data from the csv file into numpy array, delimiter is a semicolon, decimal is a comma
        data = np.genfromtxt(import_path, delimiter=';', skip_header=1, usecols=(0, 1, 2, 3), dtype=float, encoding=None)

        dist = np.zeros((data.shape[0]))  # distance to impact location, will be filled later
        for i in range(data.shape[0]):
            dist[i] = np.sqrt((data[i, 1] - impactLoc[0]) ** 2 + (data[i, 2] - impactLoc[1]) ** 2)
        targetDebris = np.zeros((data.shape[0], 4))  # array to hold all pieces with their mass and distance
        targetDebris[:, 0] = data[:, 3]  # mass
        targetDebris[:, 1] = dist  # distance to impact location
        targetDebris[:, 2] = data[:, 1]  # x coordinate
        targetDebris[:, 3] = data[:, 2]  # y coordinate

    # shuffle or sort the debris pieces
    if debris_ordering == 'random':
        np.random.shuffle(targetDebris)
    elif debris_ordering == 'distance_sorted':
        targetDebris = targetDebris[targetDebris[:, 1].argsort()]
    elif debris_ordering == 'mass_sorted':
        targetDebris = targetDebris[targetDebris[:, 0].argsort()]
    elif debris_ordering == 'mass_sorted_reverse':
        targetDebris = targetDebris[targetDebris[:, 0].argsort()[::-1]]
    elif debris_ordering == 'close_biased':
        # sort the debris pieces by distance to the impact location
        targetDebris = targetDebris[targetDebris[:, 1].argsort()]
        # shuffle the first 70% of the debris pieces
        np.random.shuffle(targetDebris[:int(0.7 * targetDebris.shape[0])])
        # afterwards shuffle the last 50% of the debris pieces to create smoother transitions
        np.random.shuffle(targetDebris[int(0.5 * targetDebris.shape[0]):])
    else:
        raise ValueError("Debris ordering not recognized. Please use 'random', 'distance_sorted', 'mass_sorted' or 'close_biased'.")
    return targetDebris