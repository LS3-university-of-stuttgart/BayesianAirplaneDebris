import numpy as np
from scipy.integrate import solve_ivp


def collisionPoints(xyz, impactLoc, penetrationDistance, ptCloud, KDTree):
    '''
    Find the collision point of a trajectory with the terrain.

    Args:
        xyz (np.ndarray): Array of trajectory points (N x 3)
        impactLoc (tuple): Impact location (x, y)
        penetrationDistance (float): Penetration distance threshold
        ptCloud (np.ndarray): Point cloud of the terrain
        KDTree (cKDTree): KDTree for the point cloud
    Returns:
        destination (np.ndarray): Coordinates of the collision point (x, y, z)
    '''

    destination = xyz[-1, :3]
    for i in range(20):
        _, index = KDTree.query(xyz[-i, :2], k=1)
        if np.linalg.norm(xyz[-i, :3] - impactLoc) > penetrationDistance and xyz[-i, 2] < ptCloud[index, 2]:
            destination = xyz[-i, :3]
        else:
            break

    return destination


def solveODExyz(piece, impactLoc, ptCloud, KDTree, segmentation=1, scaling=20):
    '''
    Solve the ODE for the trajectory of a debris piece in 3D space.

    Args:
        piece (DebrisPiece): Debris piece object containing properties like mass, area, drag coefficient, and initial velocity
        impactLoc (tuple): Impact location (x, y)
        ptCloud (np.ndarray): Point cloud of the terrain
        KDTree (cKDTree): KDTree for the point cloud
        segmentation (float): Time step for coarse segmentation (default is 1 second)
        scaling (float): Scaling factor for finer segmentation (default is 20)
    Returns:
        t (np.ndarray): Time points of the trajectory
        xyz (np.ndarray): Coordinates of the trajectory points (N x 3)
    '''

    A = piece.Ac
    m = piece.mass
    Cw = piece.Cw
    rho = 1.2041
    g = 9.8067

    y0 = np.concatenate((impactLoc, piece.vel))

    # Define the system of equations
    def systemOfEqs(t, y, m, Cw, A, rho, g, ptCloud, KDTree):
        vx, vy, vz = y[3], y[4], y[5]
        v = np.linalg.norm([vx, vy, vz])
        ax = -0.5 * Cw * A * rho * v * vx / m
        ay = -0.5 * Cw * A * rho * v * vy / m
        az = -g - 0.5 * Cw * A * rho * v * vz / m
        return [vx, vy, vz, ax, ay, az]

    # Event to detect when the piece dips below the lowest point while moving downward
    def impact_event(t, y, m, Cw, A, rho, g, ptCloud, KDTree):
        _, index = KDTree.query(y[:2], k=1)
        return y[2] - ptCloud[index, 2]
    impact_event.terminal = True  # Stop the solver when this event is triggered
    impact_event.direction = -1  # Only detect when moving downward

    # Coarse solve: 120 seconds max duration, 1-second intervals
    t_span_coarse = (0, 120)
    t_eval_coarse = np.arange(0, 120 + segmentation, segmentation)
    try:
        sol_coarse = solve_ivp(
            systemOfEqs, t_span_coarse, y0, args=(m, Cw, A, rho, g, ptCloud, KDTree),
            t_eval=t_eval_coarse, method='RK45', events=[impact_event] 
        )
    except Exception as e:
        print(f'Error in solve_ivp: {e}')
    
    # Determine the endpoint of the finer solve
    if sol_coarse.t_events[0].size > 0:  # Impact event triggered
        t_end_fine = sol_coarse.t_events[0][0]
        # Finer solve: 0.05-second intervals for the determined duration
        t_span_fine = (0, t_end_fine + (segmentation / scaling))
        t_eval_fine = np.arange(max(0, t_end_fine-10), t_end_fine + (segmentation / scaling), (segmentation / scaling))
        sol_fine = solve_ivp(
            systemOfEqs, t_span_fine, y0, args=(m, Cw, A, rho, g, ptCloud, KDTree),
            t_eval=t_eval_fine, method='RK45'
        )
    else:  # No impact detected, use coarse solution endpoint
        t_end_fine = 120
        sol_fine = sol_coarse

    return sol_fine.t, sol_fine.y.T


def findFinalLocation(piece, parameters, ptCloud, KDTree):
    '''
    Find the final location of a debris piece after its trajectory and collision with the terrain.

    Args:
        piece (DebrisPiece): Debris piece object containing properties like mass, area, drag
        parameters (Parameters): Parameters object containing simulation parameters
        ptCloud (np.ndarray): Point cloud of the terrain
        KDTree (cKDTree): KDTree for the point cloud
    Returns:
        destination (np.ndarray): Coordinates of the final collision point (x, y, z)
    '''

    t, xyz = solveODExyz(piece, parameters.impactLoc, ptCloud, KDTree)
    return collisionPoints(xyz, parameters.impactLoc, piece.penDistance, ptCloud, KDTree)
