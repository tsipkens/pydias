
import numpy as np

import scipy.sparse as sp
from scipy.sparse import eye, diags, csc_matrix
from scipy.sparse.linalg import lsqr, spsolve
from scipy.linalg import solve
from scipy.optimize import lsq_linear, nnls, least_squares, minimize, Bounds
from scipy.interpolate import interp1d
import warnings

from autils.tools import tqdm2 as tqdm


def lsq_clarabel(A, b, C=None, d=None, tol=1e-8):
    """
    Non-negative least squares, min ||A x - b||^2 s.t. x >= 0 (and C x = d),
    solved with the Clarabel interior-point solver.

    The residuals are introduced as extra variables, r = A x - b, so that the
    problem is posed as
        min r'r  s.t.  A x - r = b,  x >= 0.
    This avoids forming A'A, which is much denser (and worse conditioned) than
    A for typical kernels. The sparse LDL factorization inside Clarabel uses a
    fill-reducing (AMD) ordering, so no manual reordering/banding is required.

    Parameters:
    A   : array-like or sparse matrix (m x n)
    b   : array-like (m,)
    C   : array-like or sparse matrix, optional
          Linear equality constraint matrix (C x = d)
    d   : array-like, optional
    tol : float, optional
          Gap and feasibility tolerances passed to Clarabel.

    Returns:
    x   : ndarray (n,)
    """
    import clarabel

    A = sp.csc_matrix(A)
    b = np.asarray(b, dtype=float).ravel()
    m, n = A.shape

    # Quadratic cost on residuals only: 0.5 [x; r]' P [x; r], with P = blkdiag(0, 2I).
    P = sp.block_diag([csc_matrix((n, n)), 2 * eye(m)], format='csc')
    q = np.zeros(n + m)

    # Equality constraints (zero cone): A x - r = b (and C x = d).
    rows = [sp.hstack([A, -eye(m)])]
    rhs = [b]
    if C is not None:
        C = sp.csr_matrix(C)
        rows.append(sp.hstack([C, csc_matrix((C.shape[0], m))]))
        rhs.append(np.asarray(d, dtype=float).ravel())
    n_eq = sum(r.shape[0] for r in rows)

    # Non-negativity (nonnegative cone): -x + s = 0, s >= 0.
    rows.append(sp.hstack([-eye(n), csc_matrix((n, m))]))
    rhs.append(np.zeros(n))

    Acon = sp.vstack(rows, format='csc')
    bcon = np.concatenate(rhs)
    cones = [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(n)]

    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = tol

    sol = clarabel.DefaultSolver(P, q, Acon, bcon, cones, settings).solve()
    status = str(sol.status)
    if not status.endswith('Solved'):  # accepts Solved and AlmostSolved
        warnings.warn(f'Clarabel did not converge (status: {status}).')

    return np.maximum(np.asarray(sol.x[:n]), 0)  # remove round-off negatives


def get_init(A, b, d, d_star):
    """
    Compute an estimate of x to initialize various algorithms.

    Parameters:
    A : array
        Model matrix.
    b : array
        Data vector.
    d : array
        Particle mobility diameters for interpolation.
    d_star : array
        Setpoints for interpolation.

    Returns:
    xi : array
        The initialized estimate.
    """
    
    # Compute the initial estimate by interpolating
    # Note: b should be converted to a 1D array if it's not already
    b = np.asarray(b).flatten()
    
    # Compute the initial estimate
    xi = interp1d(d_star, b / (A @ np.ones(A.shape[1])), bounds_error=False, fill_value=0)(d)
    
    # Filter out unphysical outputs
    xi[np.isnan(xi)] = 0
    xi[np.isinf(xi)] = 0
    xi = np.maximum(0, xi)
    
    return xi


def mean_sq_err(A, x, b):
    """
    Calculates the mean squared error of the non-zero entries of b.

    Parameters:
    A : array
        Model matrix.
    x : array
        The estimated vector.
    b : array
        Data vector.

    Returns:
    sig : float
        The mean squared error of the non-zero entries of b.
    """
    
    # Calculate squared errors
    sq_err = (A @ x - b) ** 2  # squared errors
    
    # Calculate mean squared error where b is not zero
    sig = np.mean(sq_err[b != 0])
    
    return sig


def lsq(A, b, method=None, C=None, d=None, Lx=None):
    """
    Performs least-squares or equivalent optimization.

    Parameters:
    A       : array-like or sparse matrix
              Model matrix
    b       : array-like
              Data vector
    method  : str, optional
              Solver to use. Default is 'clarabel' (sparse interior point,
              non-negative). Others: 'osqp' (via cvxpy), 'osqp0', 'nnls',
              'spsolve', 'lsqr', 'lsq_linear', ...
    C       : array-like or sparse matrix
              Linear constraint matrix
    d       : array-like
              Right-hand side of linear constraints

    Returns:
    x       : array-like
              Regularized estimate
    """
    if method is None:
        method = 'clarabel'

    # Objective function for some optimization methods.
    def objective_func(x, A, b):
        # x has shape (n_particles, n_dimensions)
        # We want to compute ||Ax - b||^2 for every particle
        # Using np.dot(x, A.T) computes Ax for all particles simultaneously
        residuals = np.dot(x, A.T) - b
        return np.sum(residuals**2, axis=1)

    # --------------- LEAST-SQUARES METHODS ---------------- #
    if method == 'clarabel':
        if Lx is not None:  # append prior rows, as in the augmented system
            A = sp.vstack([sp.csr_matrix(A), Lx])
            b = np.concatenate([np.asarray(b, dtype=float).ravel(), np.zeros(Lx.shape[0])])
        x = lsq_clarabel(A, b, C=C, d=d)

    elif method == 'nnls':
        A = A.todense()
        x = nnls(A, b)[0]
        
    elif method == 'solve':  # dense solve, not recommended
        A = A.todense()
        x = solve(A.T @ A, (A.T @ b).T)

    elif method in ['spsolve', 'algebraic']:
        x = spsolve(A.T @ A, (A.T @ b))

    elif method == 'lsqr':
        x = lsqr(A, b)[0]

    elif method == 'lsq_linear':
        res = lsq_linear(A, b, bounds=(0, np.inf))[0]
        x = res['x']

    elif method in ['Nelder-Mead']:  # generally very slow
        x = minimize(lambda x: objective_func(x, A, b), np.ones(A.shape[1]), 
                     bounds=[(0, None)] * A.shape[1], method=method).x

    elif method in ['osqp0']:
        import osqp
        m, n = A.shape
        
        # Setup the Quadratic Program: 0.5*x'Px + q'x
        # P = A'A, q = -A'b
        # OSQP requires P to be a Sparse matrix in CSC format
        P = csc_matrix(A.T @ A)
        q = -(A.T @ b)
        
        # Non-negative constraint: 0 <= I*x < inf
        # This is how dedicated solvers handle bounds
        A_constraints = eye(n, format='csc')
        lower_bounds = np.zeros(n)
        upper_bounds = np.full(n, np.inf)
        
        # Initialize Solver
        prob = osqp.OSQP()
        
        # Setup and solve with MATLAB-like tolerances
        prob.setup(P, q, A_constraints, lower_bounds, upper_bounds, 
                alpha=1.0, 
                eps_abs=1e-8, 
                eps_rel=1e-8, 
                verbose=False)
        res = prob.solve()
        
        return res.x

    elif method in ['cp', 'osqp', 'ecos', 'cvxopt']:
        import cvxpy as cp  # import package
        
        n = A.shape[1]  # get shape of x
    
        xc = cp.Variable(n, nonneg=True)  # create non-negative values (instead of constraint)
        
        if Lx is not None:  # objective function
            objective = cp.Minimize(cp.sum_squares(A @ xc - b) + cp.sum_squares(Lx @ xc))
        else:
            objective = cp.Minimize(cp.sum_squares(A @ xc - b))

        constraints = [C @ xc == d] if C is not None else []  # constraints, if provided
        
        prob = cp.Problem(objective, constraints)
        
        # Solve the problem.
        prob.solve(solver='OSQP', eps_abs=1e-6, eps_rel=1e-6, adaptive_rho=True, scaling=100)
        # prob.solve(solver='CVXOPT', feastol=1e-6, abstol=1e-6, reltol=1e-6)
        # prob.solve(solver='ECOS', abstol=1e-8, reltol=1e-8)
        
        return xc.value

    elif method in ['pyswarms', 'particle-swarm']:
        import pyswarms as ps
        
        # Hyperparameters
        options = {'c1': 0.5, 'c2': 0.3, 'w': 0.9}
        n_particles = 50
        dimensions = A.shape[1]

        # Initialize and run global best PSO
        optimizer = ps.single.GlobalBestPSO(n_particles=n_particles, 
                                            dimensions=dimensions, 
                                            options=options)

        # Pass A and b as extra arguments to the objective function.
        cost, x = optimizer.optimize(objective_func, iters=500, A=A, b=b)

    else:
        raise ValueError(f'Method {method} not recognized.')

    return x

def regularization_engine(A, b, lam, Lpr0, **kwargs):
    """
    Common function for core Tikhonov method, after Lpr0 is computed.

    Parameters:
    A       : ndarray
              Model matrix
    b       : ndarray
              Data
    lam     : scalar or list
              Regularization parameter(s)
    Lpr0    : ndarray
              Prior matrix structure

    Returns: 
    x       : ndarray
              Regularized estimate
    """
    Lpr = lam * Lpr0  # incorporate regularization parameter
    pr_length = Lpr0.shape[0]  # get length of the prior from shape of Lpr0

    # Build augmented system.
    A_aug = sp.vstack([sp.csr_matrix(A), Lpr])
    b_aug = np.hstack([np.squeeze(b), np.zeros(pr_length)])

    # Solve augmented system using least-squares.
    x = lsq(A_aug, b_aug, **kwargs)
    # x = lsq(A, b, Lx=Lpr, **kwargs)

    return x


def tikhonov_lpr(order, x_length, bc=None):
    """
    Generates Tikhonov matrices/operators for the given order and boundary conditions.

    Parameters:
    order     : int
                Order of the Tikhonov regularization (0, 1, 2, 3, 4, or 34)
    x_length  : int
                Length of the vector x
    bc        : int (optional)
                Boundary conditions:
                None or []: No explicit boundary conditions
                0: Zero BCs
                1: No slope BCs
                2: No curvature BCs

    Returns:
    L         : scipy.sparse matrix
                The generated Tikhonov matrix
    """
    
    if bc is None:
        bc = 0  # Default to the same as the order if boundary condition not provided

    # Choose between order of Tikhonov operator to generate.
    if order == 0:  # 0th order Tikhonov promotes small solutions
        L = eye(x_length, format='lil')

    elif order == 1:  # 1st order Tikhonov minimizes the first derivative
        L = -eye(x_length, format='lil')
        L = diags([np.ones(x_length)], [1], shape=(x_length, x_length), format='lil') + L
        
        if bc != 0:
            L = L[:-1, :]  # Remove the last row if not zero boundary condition

    elif order == 2:  # 2nd order Tikhonov minimizes the second derivative
        L = -2 * eye(x_length, format='lil')
        L = diags([np.ones(x_length), np.ones(x_length)], [-1, 1], shape=(x_length, x_length), format='lil') + L
        
        if bc == 0:  # Zero BCs
            L[0, 1] = 0
            L[-1, -2] = 0
        elif bc == 1:  # No slope BCs
            L[0, 1] = 1
            L[-1, -2] = 1
        else:
            L = L[1:-1, :]  # Remove the first and last rows for no explicit BC

    elif order == 3:  # 3rd order Tikhonov (Central difference)
        L = diags([-0.5 * np.ones(x_length), np.ones(x_length), -np.ones(x_length), 0.5 * np.ones(x_length)],
                  [-2, -1, 1, 2], shape=(x_length, x_length), format='lil')
        
        if bc == 0:  # Zero BCs
            L[0, :] = 0
            L[-1, :] = 0
            L[0, 0] = -1
            L[-1, -1] = -1
            L = L[1:-1, :]
        else:
            L = L[2:-2, :]  # Remove two rows at both ends for no explicit BC

    elif order == 4:  # 4th order Tikhonov
        L = 6 * eye(x_length, format='lil')
        L = diags([np.ones(x_length), -4 * np.ones(x_length), -4 * np.ones(x_length), np.ones(x_length)],
                  [-2, -1, 1, 2], shape=(x_length, x_length), format='lil') + L
        
        if bc == 0:  # Zero BCs
            L[0, :] = 0
            L[-1, :] = 0
            L[0, 0] = -1
            L[-1, -1] = -1
            L = L[1:-1, :]
        else:
            L = L[2:-2, :]  # Remove two rows at both ends for no explicit BC

    elif order == 34:  # Combined 3rd and 4th order Tikhonov
        L3 = tikhonov_lpr(3, x_length, bc)
        L4 = tikhonov_lpr(4, x_length, bc)
        L = sp.vstack([L3, L4], format='lil')

    else:
        raise ValueError("The specified order of Tikhonov is not available.")

    L = sp.csr_matrix(L)

    return L

def tikhonov(A, b, lam, order=1, bc=None, Lpr0=None, solve=True, **kwargs):
    """
    Performs inversion using various order Tikhonov regularization in 2D.

    Parameters:
    A       : ndarray
              Model matrix
    b       : ndarray
              Data
    lam     : scalar or list
              Regularization parameter(s)
    order   : scalar or list (optional)
              Order of regularization or pre-computed Tikhonov matrix structure
    bc      : scalar (optional)
              Boundary conditions

    Returns:
    x       : ndarray
              Regularized estimate
    sys     : tuple
              System solved by least-squares.
    D       : ndarray
              Inverse operator (x = D @ [b;0])
    Lpr0    : ndarray
              Tikhonov matrix structure
    """
    n = A.shape[1]  # Length of x

    # Skip this is Lpr0 is given
    if Lpr0 == None:
        if type(order) == int:
            order = [order]

        # Get Tikhonov smoothing matrix
        Lpr0 = tikhonov_lpr(order[0], n, bc)

    # If solve flag is false, simply return Lpr0 without inverting system.
    if not solve: return Lpr0
    
    x = regularization_engine(A, b, lam, Lpr0, **kwargs)  # compute solution

    return x, None, None, Lpr0

def tikhonov_op(A, b, x0, lam0=1e3, **kwargs):
    """
    Python version of MATLAB tikhonov_op
    
    Parameters
    ----------
    A : ndarray
        Model matrix
    b : ndarray
        Data vector
    x0 : ndarray
        True or reference solution for optimal lambda search
    lam0 : float, optional
        Initial lambda guess

    Returns
    -------
    x : ndarray
        Regularized solution
    lambda_opt : float
        Optimized lambda
    Lpr : ndarray
        Prior covariance or related output (as returned by tikhonov)
    Gpo_inv : ndarray
        Posterior inverse covariance matrix
    """
    Lpr0 = tikhonov(A, b, lam0, solve=False, **kwargs)  # get Lpr0, to avoid recomputing each time. 

    # Define cost function computing the residual. 
    def min_fun(log10lam):
        lam = 10 ** log10lam[0]
        x_est = tikhonov(A, b, lam, Lpr0=Lpr0, **kwargs)[0]
        return x0 - x_est

    # Initial guess in log10 space.
    lam1 = np.log10(lam0)

    # Optimization.
    res = least_squares(min_fun, x0=np.array([lam1]), 
                        max_nfev=15, diff_step=0.05)  # verbose=0,

    # Get optimized output.
    lambda_opt = 10 ** res.x[0]

    # Final solution using optimal lambda
    x, _, _, _ = tikhonov(A, b, lambda_opt, Lpr0=Lpr0, **kwargs)

    return x, lambda_opt, None, Lpr0


def twomey(A, b, xi=None, iter=100, f_sigma=True, show_progress=False):
    """
    Performs inversion using the iterative Twomey approach.

    Parameters:
    A : array
        Model matrix or kernel.
    b : array
        Data vector.
    xi : array, optional
        Initial guess for the inversion. Defaults to a vector of ones.
    iter : int, optional
        Number of iterations. Defaults to 100.
    f_sigma : bool, optional
        Flag to check for convergence based on mean square error. Defaults to True.
    show_progress : bool, optional
        Flag to display a progress bar. Defaults to False (not showing bar).

    Returns:
    x : array
        The inverted result.
    """
    
    # Handle default values for parameters
    if xi is None:
        xi = np.ones(A.shape[1])
    
    x = xi

    # Display progress bar if needed
    if show_progress:
        print('Twomey progress:')
    
    # Scaling factors
    s = 1 / np.maximum(np.max(A, axis=1), 1e-10)  # avoid division by zero
    A = (s[:, np.newaxis] * A)  # scale model matrix
    b = np.maximum(b * s, 0)  # remove any negative data and scale

    lam = 1  # factor to adjust step size in Twomey
    
    # Perform Twomey iterations
    for kk in tqdm(range(1, iter + 1), disable=(not show_progress)):
        for ii in range(len(b)):
            if b[ii] != 0:
                y = np.dot(A[ii, :], x)
                if y != 0:  # avoid division by zero
                    X = b[ii] / y  # weight factor
                    C = 1 + lam * (X - 1) * A[ii, :]
                    x *= C

        # Check for convergence
        if f_sigma:
            mse = mean_sq_err(A, x, b)
            if mse < 0.01:
                if show_progress:
                    list(tqdm._instances)[-1].colour = 'green'
                    print('\033[93m' + f'Exited Twomey loop as mean square error reached: iter = {kk}.' + '\033[0m')
                return x
    
    # If did not converge after max iterations.
    print('\033[93m' + f'Exited Twomey loop at max iter.' + '\033[0m')
    
    return x


def twomark(A, b, n, xi, opt_smooth=2, Sf=1/300):
    """
    Performs inversion using the iterative Twomey-Markowski approach.
    This method adds an intermediate smoothing step to the standard Twomey routine.

    Parameters:
    A : numpy.ndarray
        Model matrix.
    b : numpy.ndarray
        Data vector.
    n : int
        Length of the first dimension of the solution, used in smoothing.
    xi : numpy.ndarray
        Initial guess for the solution.
    opt_smooth : int, optional
        Smoothing option (default is 2).
    Sf : float, optional
        Smoothing factor (default is 1/300).

    Returns:
    x : numpy.ndarray
        The estimated solution vector.
    """
    
    iter_max = 40  # Maximum number of overall Twomey-Markowski iterations
    iter_two = 150  # Maximum number of iterations in Twomey pass

    # Initial Twomey procedure
    x = xi
    x = twomey(A, b, x, iter_two)
    R = roughness(x)  # Roughness vector

    print('Twomey-Markowski progress:')
    for kk in tqdm(range(iter_max)):  # Iterate Twomey and smoothing procedure
        x_temp = np.copy(x)  # Store temporarily for the case that roughness increases
        
        # Perform smoothing
        x, _, err = markowski(A, b, x, n, 1000, opt_smooth)
        if err:
            print(err)
        
        # Perform Twomey
        x = twomey(A, b, x, iter_two)
        
        # Check roughness of solution
        R_new = roughness(x)
        if R_new > R:  # Exit if roughness has stopped decreasing
            list(tqdm._instances)[-1].colour = 'green'
            print('\033[93m' + f'Exited Twomey-Markowski loop because roughness increased: iter = {kk}.' + '\033[0m')
            x = x_temp  # Restore previous iteration
            break
        
        R = R_new
    
    return x

def roughness(x):
    """
    Computes an estimate of the roughness of the solution.
    This function is used for convergence in the Twomey-Markowski loop 
    and is based on the average, absolute value of the second derivative.

    Parameters:
    x : numpy.ndarray
        The solution vector.

    Returns:
    R : float
        The roughness of the solution.
    """
    
    R = np.abs(x[2:] + x[:-2] - 2 * x[1:-1])
    R = np.sum(R) / (len(x) - 2)
    
    return R

def markowski(A, b, x, n, iter, opt_smooth=3):
    """
    Performs Markowski smoothing, used in the Twomey-Markowski algorithm.

    Parameters:
    A : array
        Model matrix.
    b : array
        Data vector.
    x : array
        Initial guess vector.
    n : int
        The size of the grid or smoothing parameter.
    iter : int
        Number of iterations for the smoothing process.
    opt_smooth : int, optional
        Smoothing option, default is 3 for G3 matrix.

    Returns:
    x : array
        Smoothed output vector.
    G : array
        Smoothing matrix used.
    err : str
        Error message if the algorithm does not converge.
    """
    
    # Set default smoothing option if not provided
    err = None
    
    # Select smoothing matrix based on option
    if opt_smooth == 3:
        G = G3(n)
    else:
        G = G_Markowski(n)

    # Perform smoothing over multiple iterations
    for jj in range(iter):
        x = G @ x  # Apply smoothing
        
        # Exit if mean square error exceeds unity
        if mean_sq_err(A, x, b) > 2:
            return x, G, err
    
    # If not converged after max iterations
    err = f'SMOOTHING algorithm did not necessarily converge after {iter} iteration(s).'
    
    return x, G, err

def G_Markowski(n):
    """
    Generates a smoothing matrix based on the original work of Markowski.

    Parameters:
    n : int
        The size of the smoothing matrix.

    Returns:
    G : array
        Generated smoothing matrix.
    """
    
    G = tikhonov_lpr(2, n, 1)  # Call to Tikhonov method (assumed already implemented)
    
    G = np.abs(G) / 4
    G[0, 1] = 1 / 4
    G[0, 0] = 3 / 4
    G[-1, -2] = 1 / 4
    G[-1, -1] = 3 / 4
    
    return G

def G3(n):
    """
    Generates a G3 smoothing matrix.

    Parameters:
    n : int
        Size of the smoothing matrix.

    Returns:
    G : array
        Generated G3 matrix.
    """
    
    G = np.diag(np.ones(n-2), -2) + 2 * np.diag(np.ones(n-1), -1) + \
        3 * np.diag(np.ones(n)) + 2 * np.diag(np.ones(n-1), 1) + \
        np.diag(np.ones(n-2), 2)
    
    G = G / np.sum(G, axis=1, keepdims=True)
    
    return G