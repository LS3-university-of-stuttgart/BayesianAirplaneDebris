import numpy as np

from Basis.modelConstants import C as MODEL

# Slope dA/dL of the quadratic part of the area-length relation (generate_Ac) at the junction
# L = 4.6 m, per unit c. The linear tail slope b is bounded by TAIL_SLOPE_FACTOR * c so that the
# tail does not grow faster than the curve it continues.
TAIL_SLOPE_FACTOR = 0.556945 * 2.0047077 * 4.6 ** 1.0047077  # = 5.173


def cw(rng, L, A):
    '''
    Generates the drag coefficient of a debris piece based on its characteristic length L and cross-sectional area A.d

    Args:
        rng: random number generator
        L: characteristic length of the debris piece
        A: cross-sectional area of the debris piece
    Returns:
        cw: drag coefficient
    '''
    model_type = 'random' 

    if model_type == 'fixed':

        # Find out whether piece is closer to a sphere or a plate
        if A > 0.85 * L ** 2:
            # Piece is quadratic (with W = L)
            return rng.uniform(1.0, 2.05)
        elif A < 0.5 * L ** 2:
            # Piece is rectangular (with W << L)
            return rng.uniform(0.47, 0.55)
        else:
            # Piece is in range of a sphere
            u = rng.uniform(0, 1)
            if u < 0.8:
                # Piece is spherical
                return rng.uniform(0.47, 0.65)
            else:
                # Piece is rectangular (with W = 0.75*L)
                return rng.uniform(0.6, 1.55)
    
    elif model_type == 'random':
        # get a random seed for testing from time
        return rng.uniform(MODEL['cw_low'], MODEL['cw_high'])
    

def generate_Ac(rng, L, c, b):
    '''
    Generates the cross-sectional area of a debris piece based on its characteristic length L, model coefficient c, and model coefficient b.
    
    Args:
        rng: random number generator
        L: characteristic length of the debris piece
        c: model coefficient
        b: model coefficient
    Returns:
        Ac: cross-sectional area
    '''

    model_type = 'fixed'  # or 'random'

    if model_type == 'fixed':
        if L < 0.00167:
            A = c * 0.540424 * L ** 2
        elif L <= 4.6:
            A = c * 0.556945 * L ** 2.0047077
        else:
            A = c * 0.556945 * 4.6 ** 2.0047077 + b * (L - 4.6)

    elif model_type == 'random':
        A = c * rng.uniform(0.52, 0.56) * L ** rng.uniform(1.9, 2.1)

    return A


def mass(Ac, AM_ratio):
    '''
    Calculates the mass of a debris piece based on its cross-sectional area Ac and area-to-mass ratio AM_ratio.
    
    Args:
        Ac: cross-sectional area of the debris piece
        AM_ratio: area-to-mass ratio of the debris piece
    Returns:
        M: mass of the debris piece
    '''

    M = Ac / AM_ratio
    return M


def generate_L(rng, planeMass, planeVel, L_min, L_max):
    '''
    Generates the characteristic length of a debris piece. It cannot be larger than a given length, and if the minimum length is undershot, it generates again.

    Args:
        rng: random number generator
        planeMass: mass of the plane
        planeVel: velocity of the plane
        L_min: minimum characteristic length
        L_max: maximum characteristic length
    Returns:
        L: characteristic length
    '''

    y = rng.uniform(0, 1)

    # reverse engineered for fitting the desired overall distribution
    alpha = MODEL['length_exponent']
    A = alpha * (2.2138e-5 * (planeMass * planeVel) ** 0.75)
    L = (y * alpha / A) ** (1 / -alpha) - 1
    if L >= 2*L_min:
        L = 0.5*L
    else:
        L = generate_L(rng, planeMass, planeVel, L_min, L_max)

    
    '''
    L = L_max * y ** 1.71
    if L >= L_min:
        L = L
    else:
        L = generate_L(rng, L_min, L_max)
    '''

    return L


# distribution helper functions:
model_type = 'spacecraft' # or 'spacecraft', 'upperstage', 'dummy', 'fixed'

if model_type == 'upperstage':
    def sigmaL11(lambda_c):
        # SIGMAL11 helper function for areaToMassDistributionL11
        if lambda_c <= -3.5:
            sigma = 0.2
        else:
            sigma = 0.2 + 0.1333 * (lambda_c + 3.5)

        return sigma

    def muL11(lambda_c):
        # MUL11 helper function for areaToMassDistributionL11
        if lambda_c <= -1.75:
            mu = -0.3
        elif lambda_c < -1.25:
            mu = -0.3 - 1.4 * (lambda_c + 1.75)
        else:
            mu = -1

        return mu

    def alphaG11(lambda_c):
        # ALPHAG11 helper function for areaToMassDistributionG11
        if lambda_c <= -1.4:
            alpha = 1
        elif lambda_c < 0:
            alpha = 1 - 0.3571 * (lambda_c + 1.4)
        else:
            alpha = 0.5

        return alpha

    def mu1G11(lambda_c):
        # mu1G11 helper function for areaToMassDistributionG11
        if lambda_c <= -0.5:
            mu = -0.45
        elif lambda_c < 0:
            mu = -0.45 - 0.9 * (lambda_c + 0.5)
        else:
            mu = -0.9

        return mu


    def sigma2G11(lambda_c):
        # SIGMA2G11 helper function for areaToMassDistributionG11
        if lambda_c <= -1:
            sigma2 = 0.28
        elif lambda_c < 0.1:
            sigma2 = 0.28 - 0.1636 * (lambda_c + 1)
        else:
            sigma2 = 0.1

        return sigma2


    def AM_ratioL11(rng, lambda_c):

        D = rng.normal(muL11(lambda_c), sigmaL11(lambda_c))

        return D

    def AM_ratioG11(rng, lambda_c):
        sigma1 = 0.55
        mu2 = -0.9

        x = rng.uniform(0, 1)
        if x < alphaG11(lambda_c):
            D = rng.normal(mu1G11(lambda_c), sigma1)
        else:
            D = rng.normal(mu2, sigma2G11(lambda_c))
        return D

    def AM_ratio(rng, L, A):

        lambda_c = np.log10(L)
        if L > 0.11:
            D = 10 ** AM_ratioG11(rng, lambda_c)
        elif L < 0.08:
            D = 10 ** AM_ratioL11(rng, lambda_c)
        else:
            x = rng.uniform(0, 1)
            if x > (L - 0.08) / 0.03:
                D = 10 ** AM_ratioL11(rng, lambda_c)
            else:
                D = 10 ** AM_ratioG11(rng, lambda_c)

        return D


elif model_type == 'spacecraft':
    def muL11(lambda_c):
        # MUL11 helper function for areaToMassDistributionL11
        if lambda_c <= -1.75:
            mu = -0.3
        elif lambda_c < -1.25:
            mu = -0.3 - 1.4 * (lambda_c + 1.75)
        else:
            mu = -1

        return mu

    def sigmaL11(lambda_c):
        # SIGMAL11 helper function for areaToMassDistributionL11
        if lambda_c <= -3.5:
            sigma = 0.2
        else:
            sigma = 0.2 + 0.1333 * (lambda_c + 3.5)

        return sigma



    def alphaG11(lambda_c):
        # ALPHAG11 helper function for areaToMassDistributionG11
        if lambda_c <= -1.95:
            alpha = 0
        elif lambda_c < 0.55:
            alpha = 0.3 + 0.4 * (lambda_c + 1.2)
        else:
            alpha = 1

        return alpha

    def mu1G11(lambda_c):
        # mu1G11 helper function for areaToMassDistributionG11
        if lambda_c <= -1.1:
            mu1 = -0.6
        elif lambda_c < 0:
            mu1 = -0.6 - 0.318 * (lambda_c + 1.1)
        else:
            mu1 = -0.95

        return mu1

    def sigma1G11(lambda_c):
        # SIGMA2G11 helper function for areaToMassDistributionG11
        if lambda_c <= -1.3:
            sigma1 = 0.1
        elif lambda_c < -0.3:
            sigma1 = 0.1 + 0.2 * (lambda_c + 1.3)
        else:
            sigma1 = 0.3

        return sigma1

    def mu2G11(lambda_c):
        # mu1G11 helper function for areaToMassDistributionG11
        if lambda_c <= -0.7:
            mu2 = -1.2
        elif lambda_c < -0.1:
            mu2 = -1.2 - 1.333 * (lambda_c + 0.7)
        else:
            mu2 = -2.0

        return mu2

    def sigma2G11(lambda_c):
        # SIGMA2G11 helper function for areaToMassDistributionG11
        if lambda_c <= -0.5:
            sigma2 = 0.5
        elif lambda_c < -0.3:
            sigma2 = 0.5 - (lambda_c + 0.5)
        else:
            sigma2 = 0.3

        return sigma2


    def AM_ratioL11(rng, lambda_c):

        D = rng.normal(muL11(lambda_c), sigmaL11(lambda_c))

        return D

    def AM_ratioG11(rng, lambda_c):

        x = rng.uniform(0, 1)
        if x < alphaG11(lambda_c):
            D = rng.normal(mu1G11(lambda_c), sigma1G11(lambda_c))
        else:
            D = rng.normal(mu2G11(lambda_c), sigma2G11(lambda_c))
        return D

    # sample a random value for the area to mass ratio
    def AM_ratio(rng, L, A):

        lambda_c = np.log10(L)
        if L > 0.11:
            D = 10 ** AM_ratioG11(rng, lambda_c)
        elif L < 0.08:
            D = 10 ** AM_ratioL11(rng, lambda_c)
        else:
            x = rng.uniform(0, 1)
            if x > (L - 0.08) / 0.03:
                D = 10 ** AM_ratioL11(rng, lambda_c)
            else:
                D = 10 ** AM_ratioG11(rng, lambda_c)

        return D * 10 ** MODEL['am_log_shift']
    
elif model_type == 'dummy':
    def AM_ratio(rng, L, A):

        # Find out whether piece is closer to a sphere or a plate
        if A > 0.85 * L ** 2:
            # Piece is quadratic (with W = L)
            D = rng.lognormal(mean=-2, sigma=1)  # Example values for mean and sigma
        elif A < 0.5 * L ** 2:
            # Piece is rectangular (with W << L)
            D = rng.lognormal(mean=-3, sigma=1)
        else:
            # Piece is in range of a sphere
            u = rng.uniform(0, 1)
            if u < 0.8:
                # Piece is spherical
                D = rng.lognormal(mean=-0.5, sigma=0.85)
            else:
                # Piece is rectangular (with W ~= 0.75*L)
                D = rng.lognormal(mean=-5, sigma=2)

        return D

elif model_type == 'fixed':
    def AM_ratio(rng, L, A):
        # Fixed area to mass ratio for testing purposes
        return 1

else:
    raise ValueError("Invalid model type specified. Choose 'upperstage', 'spacecraft', or 'dummy'.")