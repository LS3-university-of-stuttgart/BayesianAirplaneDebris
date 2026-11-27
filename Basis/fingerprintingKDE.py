from scipy.stats import gaussian_kde as gKDE
import numpy as np


def createKDEFingerprint(simulatedDebris, impactLoc, bw):
    '''
    This function creates a heatmap of mass and x- and y-distance from impact of the simulated debris cloud, using the KDE method.

    Parameters
    ----------
    simulatedDebris : numpy.ndarray
        The simulated debris cloud, based on parameters.
    impactLoc : numpy.ndarray
        The impact location of the crash: [x, y].
    bw : float or str
        The bandwidth or bandwidth estimation method for the KDE.
    

    Returns
    -------
    kde : scipy.stats.gaussian_kde
        The KDE object of the simulated debris cloud.
    scale : numpy.ndarray
        The scale of the heatmap, for reference in visualization tasks.
    '''
    # normalize x and y coordinates with impact location
    x = simulatedDebris[:, 2] - impactLoc[0]
    y = simulatedDebris[:, 3] - impactLoc[1]
    # build the data for the KDE
    data = np.column_stack((simulatedDebris[:, 0], x, y)).T
    # create and fit KDE object
    kde = gKDE(data, bw_method=bw)
    # calculate the scale of the heatmap from minimum and maximum values 
    # of the simulated debris cloud, with padding to ensure all points are inside
    scale = np.array([simulatedDebris[:, 0].min()-1, simulatedDebris[:, 0].max()+1, \
                      x.min()-5, x.max()+5, y.min()-5, y.max()+5])

    # return the KDE object and the scale
    return kde, scale
   
def evaluateKDEFingerprint(targetDebris, KDE, impactLoc, distance_bias='unbiased'):
    '''
    This function calculates a basic metric for the comparison of a target debris cloud and a heatmap.
    The score is based on the kernel density estimation of the simulated debris cloud.
    Since the KDE is used, the score is interpretable as log-likelihood.

    Parameters
    ----------
    targetDebris : numpy.ndarray
        The target debris cloud in question.
    KDE : scipy.stats.gaussian_kde
        The KDE object of the simulated debris cloud.
    impactLoc : numpy.ndarray
        The impact location of the crash: [x, y].

    Returns
    -------
    score : float
        The score of the comparison, based on the KDE, consequently interpretable as log-likelihood.

    '''
    
    # heatmapWXY
    loglikelihood = 0
    bias_norm = 0
    min_add = -1000
    max_dist = np.max(targetDebris[:, 1])
    # normalize the x and y coordinates with the impact location
    for p in range(len(targetDebris)):
        x = targetDebris[p, 2] - impactLoc[0]
        y = targetDebris[p, 3] - impactLoc[1]
        w = targetDebris[p, 0]

        # calculate the likelihood
        weight = np.squeeze(KDE.evaluate([w, x, y]))

        # add a correction factor based on the distance from the impact location
        if distance_bias == 'unbiased':
            factor = 1
        elif distance_bias == 'radius':
            factor = 0 if targetDebris[p, 1] < 10 else 1
        elif distance_bias == 'inverse':
            factor = (targetDebris[p, 1] / max_dist)
        elif distance_bias == 'inverse_root':
            factor = np.sqrt(targetDebris[p, 1] / max_dist)
        elif distance_bias == 'log':
            if targetDebris[p, 1] == 0:
                factor = 0
            else:
                factor = np.log(targetDebris[p, 1])
        else:
            raise ValueError("Distance bias not recognized")

        # sum the bias for normalization
        bias_norm += factor

        # apply the factor to the weight and for normalization
        if weight == 0 or factor == 0:
            log_contribution = min_add
        else:
            log_contribution = np.log(weight) + np.log(factor)
        
        # sum the loglikelihood
        loglikelihood += log_contribution
        
    # normalize the loglikelihood if distance bias is applied
    if bias_norm == 0:
        result = min_add * len(targetDebris)
    else:
        result = loglikelihood - np.log(bias_norm)

    # convert to geometric average
    result = result / len(targetDebris)
    
    return result
