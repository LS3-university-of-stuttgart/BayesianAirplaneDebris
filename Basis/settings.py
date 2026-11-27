import numpy as np
import ast


# settings object for all options of the workflow
# used mainly for the transfer of the settings from and to the UI

class Settings:
    '''
    basic dictionary to store all settings for the workflow
    '''

    def __init__(self):
        # create a dictionary to store all settings
        self.settings = {}
        # fill the dictionary with the default values
        self.set_default()

    def set_default(self):
        # set the default values in the dictionary
        self.settings = {
            'course': 0,
            'planeVel': 100,
            'sinkRate': -10,
            'phi': 0.5,
            'c': 0.35,
            'b': 1.0,
            'debris_ordering': 'random',
            'use_partial_target': False,

            'planeMass': 10000.00,
            'planeLen': 10.00,
            'minDebris': 0.05,
            'minP': 15.0,
            'maxP': 30.0,
            'devP': 5,
            'impactLoc': np.array([0.0, 0.0, 0.0]),
            'lowestPoint': 0,
            'highestPoint': 10000,

            'sample_size': 10,
            'total_simulations': 1000,

            'particle_number': 50,
            'debris_progression': 'linear',
            'debris_percentages': [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100],
            'regularization_percentages': [10.0, 10.0, 10.0, 5.0, 5.0, 5.0],
            'converging_regu': False,
            'adaptive_regu': False,

            'heatmap_size': 100,
            'identifier': [1, 1, 1, 1, 1],

            'sc_name': 'NO_NAME_GIVEN',
            'sampling_propagation': 'low_variance',
            'sampling_prediction': 'standard',
            'n_o_pred_samples': 100,
            'distance_bias': 'unbiased',

            'prior_identifier': [0, 0, 0, 0, 0], # ['unif'/'vmises', 'unif'/'trnorm', 'unif'/'trnorm', 'unif'/'trnorm', 0]
            'prior_bounds': [[0, 360], [30, 300], [-250, -15], [0.05, 0.95], [0.1, 1.4], [0.2, 2.0]],
            'prior_positional': np.array([0, 0, 0, 0, 0, 0]),
            'prior_spread': np.array([1., 1., 1., 1., 1., 1.]),

            'ptCloud direct load': False,
            'library load': False,
            'import_target': False,
            'path_laspy': ' ',
            'path_ptCloud': ' ',
            'path_library': ' ',
            'path_target': ' ',

            'verbose_level': 1,
            'debugging_mode': False,
            'exhaustive_save': False,
            'export_mode': False,
            'visualization_mode': False
        }

    def debug_print(self):
        # print all key-value pairs in the dictionary
        for key, value in self.settings.items():
            print(str(key) + ': ' + str(value))

    def set(self, key, value):
        # set the value in the dictionary
        self.settings[str(key)] = value

    def get(self, key):
        # get the value from the dictionary
        return self.settings[str(key)]

    def parse_value(value):
        # Very blunt way to parse values from a text file, raises exceptions with not quoted strings
        # Works only by implicit type casting atm
        try:
            # Convert string representations of Python literals to their native types
            parsed = ast.literal_eval(value)
            # Convert lists to numpy arrays if they contain mixed numbers (floats/ints)
            if isinstance(parsed, list):
                if all(isinstance(i, int) for i in parsed):
                    return parsed  # Leave as Python list if all elements are integers
                elif all(isinstance(i, (int, float)) for i in parsed):
                    return np.array(parsed)  # Convert to numpy array for numerical arrays
            return parsed
        except (ValueError, SyntaxError):
            # Return as string if literal_eval fails
            return value.strip()
    
    def get_from_txt(self, file):
        # read all key-value pairs from the file
        with open(file, 'r') as file:
            for line in file:
                if line.startswith('#') or line.strip() == '':
                    continue
                else:
                    # split the line into key and value
                    key, value = line.split(': ')
                    self.settings[key.strip()] = Settings.parse_value(value.strip())

    def safe_to_txt(self, filepath):
        # write all key-value pairs to the file
        with open(filepath, 'w') as file:
            for key, value in self.settings.items():
                file.write(str(key) + ': ' + str(value) + '\n')


'''
list of options to implement:
                                                                   # NWfA                           # Single                # Grid UQ                           # SensAna
# info                                                                                                                      grid is (hard-)set in code          probe points are (hard-)set in code
                                                                   
# crash parameters                                                 
course                                                             Target param                     Sim param               Target param                        unused
planeVel                                                           Target param                     -"-                     Target param                        |
sinkRate                                                           Target param                     -"-                     Target param                        |
phi                                                                Target param                     -"-                     Target param                        |
c                                                                  Target param                     -"-                     Target param                        |
b                                                                  Target param                     -"-                     Target param                        |_

debris_ordering                                                    Target pieces reveal order       unused                  Debris pieces reveal order          unused

# Grid UQ
use_partial_target                                                 unused                           unused                  Use only half                       unused
debris_deletion_percent                                            unused                           unused                  Remove from each sim                unused

# static parameters
planeMass                                                          Target & Particles               Sim param               Target & Sim param                  Sim param
planeLen                                                           Target & Particles               -"-                     -"-                                 -"-
minDebris                                                          Target & Particles               -"-                     -"-                                 -"-
minP                                                               Target & Particles               -"-                     -"-                                 -"-
maxP                                                               Target & Particles               -"-                     -"-                                 -"-
devP                                                               Target & Particles               -"-                     -"-                                 -"-
impactLoc                                                          Target & Particles               -"-                     -"-                                 -"-
(lowestPoint)                                                      (auto set)                       (auto set)              (auto set)                          (auto set)
(highestPoint)                                                     (auto set)                       (auto set)              (auto set)                          (auto set)

# single step no target
sample_size                                                        unused                           sims per particle       unused                              unused
total_simulations                                                  unused                           total number of sims    unused                              unused

# general
sc_name                                                            name for i/o folder loc          <--                     <--                                 <--

# particle filter
particle_number                                                    Particles per step               unused                  unused                              unused

debris_progression                                                 scheme for debris reveal         |                       |                                   |                                
debris_percentages                                                 available debris per step        |                       |                                   |
regularization_percentages                                         of whole range per param         |                       |                                   |
converging_regu                                                    activate converging fixed scheme |                       |                                   |
adaptive_regu                                                      activate adaptive scheme         |                       |_                                  |_

heatmap_size                                                       sim per particle                 |                       sim per gridpoint                   sim per probe point
identifier                                                         params for inference             |                       1 for all changing param in grid    1 for all changing param   
sampling_propagation                                               sampling procedure of pf         |                       unused                              unused
sampling_prediction    # actually dead atm                         samp prod for prediction         |                       |                                   |
n_o_pred_samples                                                   number drawn from library        |                       |_                                  |
distance_bias                                                      bias for weighting in kde        |_                      bias for weighting in kde           |_

# priors
prior_identifier                                                   if and which prior per param     unused                  unused                              unused
prior_bounds                                                       min/max tuple per param          |                       |                                   |
prior_positional                                                   per param                        |                       |                                   |
prior_spread                                                       per param (kappa for vMises)     |_                      |_                                  |_

# misc
ptCloud direct load                                                load topo from ptCloud file      <--                     <--                                 <--
library load                                                       load a previous library          unused                  unused                              unused
import_target                                                      load target from file            unused                  load target from file               unused       

# external file paths
path_laspy                                                         path to topo (las/laz)           <--                     <--                                 <--
path_ptCloud                                                       path to ptCloud topo (npy)       <--                     <--                                 <--
path_library                                                       path to prev. lib (npy)          unused                  unused                              unused
path_target_debris                                                 path to target (csv)             unused                  path to target (csv)                unused

# debugging
verbose_level                                                      0, 1=particles, 2=debug          <--                     <--                                 <--
debugging_mode                                                     option for special output        <--                     <--                                 <--
exhaustive_save                                                    write all info on sim debris     <--                     <--                                 <--
export_mode                                                        write add. files                 <--                     <--                                 write summary statistics
visualization_mode                                                 create vis for every step        <--                     unused                              create vis for each probe point
'''