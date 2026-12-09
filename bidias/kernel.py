
import numpy as np

from scipy.ndimage import gaussian_filter

from autils import autils
from autils.autils import textdone
from tfer import tfer
from odias.kernel import apply_charging


def check_type(types, name):
    """
    Return the position of name in the list types, or None if absent.
    """
    return types.index(name) if name in types else None


def expand_sp(sp0, grid_b, prop_pma, dim=0):
    """
    Expands PMA setpoints (Setpoint) to match the masses in a grid of setpoints.
    """
    m_b = grid_b.elements[:, dim]
    omega = np.zeros_like(m_b)
    v = np.zeros_like(m_b)

    # Loop through setpoints and compare to masses in grid.
    for m_star, omega_ii, v_ii in zip(sp0.m_star, sp0.omega, sp0.V):
        mask = m_b == m_star * 1e18
        omega[mask] = omega_ii
        v[mask] = v_ii

    return tfer.Setpoint(prop_pma, V=v, omega=omega)


def _unique_consecutive(s):
    """
    Remove consecutive duplicates from s, preserving order.
    Returns unique values and index such that su[idx] = s.
    """
    s = np.asarray(s)
    new = np.r_[True, s[1:] != s[:-1]]
    return s[new], np.cumsum(new) - 1


def _expand(Lambda, idx_star, idx):
    """
    Map a transfer function evaluated at unique setpoints and particles back
    to the full set, adding a charge dimension if needed.
    """
    return np.atleast_3d(Lambda)[idx_star][:, idx]


def _unique(x):
    """
    Unique rows of x (or unique entries of a vector) and the inverse index.
    """
    u, idx = np.unique(np.asarray(x), return_inverse=True, axis=0)
    return u, np.ravel(idx)


def resolve_particle_dims(grid, types, massmob=None):
    """
    Compute particle properties for each element of a grid, converting
    between dimensions as needed.

    Parameters
    ----------
    grid : Grid
        Grid with elements in the dimensions given by types.
    types : list of str
        Dimension types, from: 'dm' (mobility diameter, nm), 'mp' (mass, fg),
        'da' (aerodynamic diameter, nm), 'rho' (effective density, kg/m3),
        'mrbc' (refractory black carbon mass, fg), 'frbc' (rBC mass fraction).
    massmob : dict, optional
        Mass-mobility properties (e.g., PMA properties), used to compute dm
        from mp when no other information is available.

    Returns
    -------
    dict
        Keys 'dm', 'mp', 'da', and 'mrbc' (None where unavailable).
    """
    el = grid.elements
    dm_idx, mp_idx, da_idx, rho_idx, mrbc_idx, frbc_idx = \
        [check_type(types, t) for t in ['dm', 'mp', 'da', 'rho', 'mrbc', 'frbc']]
    dm, mp, da, mrbc = None, None, None, None

    # -------- MASS --------
    if mp_idx is not None:
        mp = el[:, mp_idx]
    elif rho_idx is not None:
        rho = el[:, rho_idx]
        if dm_idx is None:  # then assume da is available
            dm = autils.da_rhoeff2dm(el[:, da_idx] * 1e-9, rho) * 1e9
        else:
            dm = el[:, dm_idx]
        mp = (np.pi / 6) * rho * dm ** 3 * 1e-9  # now compute mass

    # -------- MOBILITY --------
    if dm_idx is not None:
        dm = el[:, dm_idx]
    elif da_idx is not None and mp_idx is not None:  # use da and mp to compute dm
        dm = autils.mp_da2dm(mp * 1e-18, el[:, da_idx] * 1e-9) * 1e9
    elif mp_idx is not None:  # apply mass-mobility relationship
        if massmob is None:
            raise ValueError('Mass-mobility information (e.g., PMA properties) is required to compute dm.')
        print('Invoking mass-mobility relationship to determine dm.')
        dm = autils.mp2dm(mp * 1e-18, massmob) * 1e9

    # -------- AERODYNAMIC --------
    if da_idx is not None:
        da = el[:, da_idx]
    elif mp is not None:
        da = autils.dm_mp2da(dm * 1e-9, mp * 1e-18) * 1e9

    # -------- rBC MASS (SP2) --------
    if mrbc_idx is not None:
        mrbc = el[:, mrbc_idx]
    elif frbc_idx is not None:  # then, convert from frbc
        mrbc = el[:, frbc_idx] * mp

    return {'dm': dm, 'mp': mp, 'da': da, 'mrbc': mrbc}


def build(grid_i, spec, z=None, types=None, detect='number'):
    """
    Interfaces with transfer function and charge fractions to build kernels for bidimensional problems.

    Parameters
    ----------
    grid_i : Grid
        Grid on which the kernel is evaluated.
    spec : list of lists
        Classifiers, each as a list:
        - ['dma', d_star, prop_dma]
        - ['pma', sp, prop_pma] (sp is a tfer.Setpoint)
        - ['aac', da_star or sp, prop_aac, opts] (opts is optional)
        - ['sp2', mrbc_star] or ['bin', s_star, dim]
        - ['charger', *args] (args passed to tfer.charger)
    z : array-like, optional
        Charge states (default: 1, 2, 3).
    types : list of str, optional
        Grid dimension types. Defaults to grid_i.type (or ['dm', 'mp']).
    detect : str, optional
        'number' (default) or 'charge' (e.g., electrometer, weights by charge state).

    Returns
    -------
    A : np.ndarray
        Kernel, summed over charge states.
    Ac : np.ndarray
        Kernel resolved by charge state.
    """
    print('\r' + '\033[36m' + '[ BUILDING KERNEL ]' + '\033[0m')

    #== Parse inputs =================================#
    if z is None or len(z) == 0:
        z = np.arange(1, 4)  # default charge states

    if types is None:
        types = getattr(grid_i, 'type', None) or ['dm', 'mp']  # default: mass-mobility grid

    # Mass-mobility information, from PMA properties (if available).
    massmob = next((s[2] for s in spec if s[0] == 'pma'), None)
    dims = resolve_particle_dims(grid_i, types, massmob)
    dm, mp, da, mrbc = dims['dm'], dims['mp'], dims['da'], dims['mrbc']

    # -------- EVALUATE TRANSFER FUNCTIONS --------
    # Each is evaluated at unique setpoints and particles to speed computation.
    Lambda = []
    for s in spec:  # loop over classifiers
        classifier = s[0]

        if classifier == 'charger':  # add charger and charge fractions
            print('Computing charger contribution ...', end="", flush=True)
            d, idx = _unique(dm)
            f_z = tfer.charger(d, z, *s[1:])
            Lambda.append(np.expand_dims(f_z, 0)[:, idx, :])  # broadcasts over setpoints

        elif classifier in ['dma', 'smps']:  # differential mobility analyzer
            print('Computing DMA contribution ...', end="", flush=True)
            d_star, idx_star = _unique(s[1])
            d, idx = _unique(dm)
            Lambda.append(_expand(tfer.dma(d_star, d, z, s[2]), idx_star, idx))

        elif classifier == 'pma':  # particle mass analyzer (CPMA/APM)
            print('Computing PMA contribution ...', end="", flush=True)
            sp, idx_star = s[1].unique()
            v, idx = _unique(np.vstack((mp, dm)).T)
            Lambda.append(_expand(tfer.pma(sp, v[:, 0], v[:, 1], z, s[2], '1C_diff'), idx_star, idx))

        elif classifier in ['sp2', 'bin']:  # binned contributions (also used for SP2)
            print('Computing binned contribution ...', end="", flush=True)
            sv = mrbc if classifier == 'sp2' else grid_i.elements[:, s[2]]

            # Separate procedure to find unique values, as order matters.
            s_star, idx_star = _unique_consecutive(s[1])
            sv, idx = _unique_consecutive(sv)
            Lambda.append(_expand(tfer.bin(s_star, sv), idx_star, idx))

        elif classifier == 'aac':  # aerodynamic classifier (e.g., AAC)
            print('Computing AAC contribution ...', end="", flush=True)
            if isinstance(s[1], tfer.Setpoint):
                sp, idx_star = s[1].unique()
            else:
                sp, idx_star = _unique(s[1])

            opts = s[3] if len(s) > 3 else None
            if dm is None:
                v, idx = _unique(da)
                L = tfer.aac(sp, v, s[2], opts)
            else:
                v, idx = _unique(np.vstack((da, dm)).T)
                L = tfer.aac(sp, v[:, 0], s[2], opts, dm=v[:, 1])
            Lambda.append(_expand(L, idx_star, idx))

        else:
            raise ValueError(f"Unknown classifier: '{classifier}'.")

        textdone(inline=True)

    # Compile the kernel
    print("Compiling kernel ...", end="", flush=True)
    Ac = Lambda[0]
    for L in Lambda[1:]:
        Ac = Ac * L  # cannot use *= as dimensions may change

    # Zero any NaN values (e.g., can occur when using dm-mp grid with AAC).
    Ac[np.isnan(Ac)] = 0

    # If detector measures charge (i.e., electrometer), adjust charge state weighting.
    if detect == 'charge' and np.shape(Ac)[2] == len(z):
        print(' + charge weighting ...', end="", flush=True)
        A = np.sum(Ac * np.expand_dims(z, [0, 1]), axis=2)

    else:  # otherwise sum to get count/number
        A = np.sum(Ac, axis=2)

    # Multiply by grid area
    A = A * grid_i.dr()[0]

    textdone(inline=True)

    print('\r' + '\033[36m' + '[ COMPLETE! ]' + '\033[0m' + '\n\n')

    return A, Ac


def build_charge(grid_i, prop_dma=None, grid_b=None, z1=None):
    """
    Wrapper to generate code for a kernel to invert the charge distributions
    instead of the size distribution.
    """

    z = grid_i.edges[check_type(grid_i.type, 'z')]
    d1 = grid_b.elements[:, check_type(grid_b.type, 'dstar1')]
    d2 = grid_b.elements[:, check_type(grid_b.type, 'dstar2')]

    # -- First classifier --
    A1, _ = build(grid_i, [['dma', d1, prop_dma], ['charger']], z1)

    # -- Second classifier --
    _, A2c = build(grid_i, [['dma', d2, prop_dma]], z)

    A2d = np.zeros(A2c.shape[:2])

    for ii in range(A2c.shape[1]):
        z_ii = int(grid_i.elements[ii, 1])
        A2d[:, ii] = A2c[:, ii, np.where(z == z_ii)[0][0]]

    A = A1 * A2d

    return A


def gen_smps_t(d_star, t_star, d, t, z=None, argin_dma=None, argin_z=None):
    """
    Evaluates the transfer function of a differential mobility analyzer (DMA)
    with an additional time dimension.

    Parameters:
    ----------
    d_star : np.ndarray
        Setpoint mobility diameter [nm].
    t_star : np.ndarray
        Setpoint times.
    d : np.ndarray
        Particle mobility diameter [nm].
    t : np.ndarray
        Particle times.
    z : np.ndarray, optional
        Charge states, defaults to -1, ..., -4.
    argin_dma : DMAProp or list, optional
        Arguments for tfer.dma, after z (e.g., DMA properties).
    argin_z : list, optional
        Arguments for tfer.charger, after z (e.g., model).

    Returns:
    -------
    Omega : np.ndarray
        Transfer function.
    """
    if z is None:
        z = -np.arange(1, 5)  # Default charge states

    argin_dma = [] if argin_dma is None else (argin_dma if isinstance(argin_dma, list) else [argin_dma])
    argin_z = [] if argin_z is None else (argin_z if isinstance(argin_z, list) else [argin_z])

    Omega_z = tfer.dma(d_star, d, np.abs(z), *argin_dma)
    Omega, _, _, _ = apply_charging(Omega_z, d, z, *argin_z)

    Omega = gaussian_filter(Omega, 0.5)  # soften, to avoid kernel noise

    # Incorporate time
    tu = np.unique(t)
    B0 = tfer.bin(t_star, tu, mode='linear')
    B0 = gaussian_filter(B0, 1)  # soften, to avoid kernel noise

    B = np.zeros_like(Omega)
    for ii in range(len(tu)):
        nu = sum(t == tu[ii])
        B[:, t == tu[ii]] = np.expand_dims(B0[:, ii], 1) * np.ones((1, nu))

    return Omega * B
