"""
Transfer functions for aerosol classifiers and charging.

Conventions:
- Setpoint objects store quantities in SI units (e.g., m_star in kg, da_star in m).
- Evaluation points are in "convenient" units: diameters in nm and masses in fg.
- Transfer functions return Lambda with shape (n_setpoints, n_points) or, for
  functions that depend on charge state, (n_setpoints, n_points, n_charges).
"""

import warnings

import numpy as np

from scipy.special import erf
from scipy.optimize import fsolve, brentq
from scipy.integrate import odeint

from tqdm import tqdm

from autils import autils, props


# NOTE: Physical constants are defined locally in each model, using the values from
# the original implementations, so that results are reproducible. These differ
# slightly between models and from CODATA values (< 1e-5 relative; ~0.5% for Fuchs).

# Constants for the Fuchs charging model: elementary charge [C], Boltzmann constant [J/K],
# Coulomb constant [N m^2/C^2], and Avogadro's number [1/mol].
_FUCHS_CONSTANTS = (1.6e-19, 1.38e-23, 9e9, 6.023e23)


#== Shape helpers =================================================#
def _row(x):
    """Reshape input to a row vector (1 x n)."""
    return np.reshape(np.asarray(x, dtype=float), (1, -1))

def _col(x):
    """Reshape input to a column vector (n x 1)."""
    return np.reshape(np.asarray(x, dtype=float), (-1, 1))


#== Setpoints =====================================================#
class Setpoint(autils.ComputedProperties):
    """
    One or more classifier setpoints, for a PMA (type='pma') or AAC (type='aac').

    All quantities are in SI units (e.g., m_star in kg, da_star in m).
    Missing setpoint parameters are computed from those that are given, e.g.:
        Setpoint(prop_pma, m_star=m_star, Rm=3)
        Setpoint(prop_pma, V=V, omega=omega)
        Setpoint(prop_aac, type='aac', da_star=da_star)

    Access:
        sp['V']  -> column vector (n x 1), as used by the transfer functions.
        sp.V     -> 1D array.
        sp[idx]  -> new Setpoint containing a subset of setpoints
                    (idx is an integer, slice, index array, or boolean mask).
        sp.n     -> number of setpoints.

    PMA keys:
        m_star, Rm, V, omega (angular speed at rc), omega1, omega2,
        alpha, beta, m_max, m_star_fg (m_star in fg)
    AAC keys:
        da_star, tau_star, omega, Qsh, Qexh, Rt, Rs
    """

    def __init__(self, prop, type='pma', **kwargs):
        # Convert inputs to 1D float arrays (e.g., handles lists and pandas Series).
        kwargs = {k: (None if v is None else np.atleast_1d(np.asarray(v, dtype=float)).ravel())
                  for k, v in kwargs.items()}

        # By default, the AAC setpoint uses the flows in prop.
        if type == 'aac' and all(kwargs.get(k) is None for k in ['Qsh', 'Qexh', 'Rt']):
            kwargs['Qsh'] = np.atleast_1d(prop['Qsh'])
            kwargs['Qexh'] = np.atleast_1d(prop['Qexh'])

        super().__init__(**kwargs)  # use of ComputedProperties class
        self.prop = prop
        self.type = type
        self.toignore = ['toignore', 'prop', 'type']

        self.check_lengths()  # broadcast inputs to the same length
        self._solve()  # compute missing parameters

    # --- Access ---
    def __getitem__(self, key):
        if not isinstance(key, str):  # then select a subset of setpoints
            return self._subset(key)
        out = super().__getitem__(key)
        if isinstance(out, np.ndarray):
            out = np.expand_dims(out, 1)
        return out

    @property
    def n(self):
        """Number of setpoints."""
        return max(np.size(v) for k, v in self.data.items()
                   if k not in self.toignore and v is not None)

    def _subset(self, idx):
        if np.isscalar(idx):
            idx = [idx]
        new = Setpoint.__new__(Setpoint)
        autils.ComputedProperties.__init__(new, **{
            k: (v if (k in self.toignore or v is None) else np.atleast_1d(v)[idx])
            for k, v in self.data.items()})
        new.toignore = list(self.toignore)
        return new

    def unique(self, tol=1e-4):
        """
        Find unique setpoints (to a relative tolerance of tol).

        Returns
        -------
        Setpoint
            Unique setpoints (exact values from the first occurrence of each).
        np.ndarray
            Index such that sp_unique[idx] reproduces the original setpoints.
        """
        _, idx = super().unique(tol)
        _, first = np.unique(idx, return_index=True)
        return self[first], idx

    # --- Computation logic ---
    def _solve(self):
        if self.type == 'pma':
            self._solve_pma()
        elif self.type == 'aac':
            self._solve_aac()
        else:
            raise ValueError(f"Classifier type '{self.type}' not available in Setpoint.")

    def _solve_pma(self):
        prop = self.prop
        r1, r2, rc, r_hat, omega_hat = prop['r1'], prop['r2'], prop['rc'], prop['r_hat'], prop['omega_hat']

        # Constants relating omega1 to alpha and beta.
        c_alpha = (r_hat ** 2 - omega_hat) / (r_hat ** 2 - 1)
        c_beta = r1 ** 2 * (omega_hat - 1) / (r_hat ** 2 - 1)
        e = 1.60218e-19  # elementary charge [C]
        c_V = np.log(1 / r_hat) / e  # relates m_star to V

        # Special code for resolution input.
        Rm = self.data.get('Rm')
        m_star = self.data.get('m_star')
        if Rm is not None and m_star is not None and self.data.get('omega') is None:
            n_B = get_nb(m_star, prop)
            B_star, _, _ = autils.mp2zp(m_star, prop, 1, prop['T'], prop['p'])
            m_rat = 1 / Rm + 1  # m_max / m_star
            self.omega = np.sqrt(prop['Q'] / (m_star * B_star * 2 * np.pi * rc ** 2 * prop['L'] *
                                              (m_rat ** (n_B + 1) - m_rat ** n_B)))

        # Define conversion functions.
        funcs = {
            'omega1': [
                lambda omega: omega / (c_alpha + c_beta / rc ** 2),
                lambda m_star, V: np.sqrt(V / (m_star * c_V)) / (c_alpha * rc + c_beta / rc),
            ],
            'alpha': lambda omega1: omega1 * c_alpha,
            'beta': lambda omega1: omega1 * c_beta,
            'omega': lambda alpha, beta: alpha + beta / rc ** 2,
            'omega2': lambda alpha, beta: alpha + beta / r2 ** 2,
            'V': lambda m_star, alpha, beta: m_star * c_V * (alpha * rc + beta / rc) ** 2,
            'm_star': lambda V, alpha, beta: V / (c_V * (alpha * rc + beta / rc) ** 2),
            'm_star_fg': lambda m_star: m_star * 1e18,
        }
        self.apply_functions(funcs)

        # Fill resolution if missing.
        if self.data.get('Rm') is None:
            self.Rm, _ = get_resolution(self.m_star, self.omega, prop)
        self.m_max = self.m_star * (1 / self.Rm + 1)

    def _solve_aac(self):
        prop = self.prop
        A = np.pi * (prop['r2'] + prop['r1']) ** 2 * prop['L']
        mu = autils.mu(T=prop['T'], p=prop['p'])
        Q_aero = prop['Qs'] + prop['Qa']

        def dcc(da_star):  # derivative of slip correction
            return (autils.cc(da_star + 1e-12) - autils.cc(da_star - 1e-12)) / (2 * 1e-12)

        # Define conversion functions.
        funcs = {
            'da_star': lambda tau_star: calc_d_star(tau_star, mu),
            'tau_star': [
                lambda da_star: autils.cc(da_star) * 1e3 * da_star ** 2 / (18 * mu),
                lambda omega, Qsh, Qexh: (Qsh + Qexh) / (A * omega ** 2),
            ],
            'Qsh': [
                lambda Qexh: Qexh,  # if not given as input, default back
                lambda Rt: Rt * Q_aero / 2,
            ],
            'Qexh': lambda Qsh: Qsh,
            'omega': lambda tau_star, Qsh, Qexh: np.sqrt((Qsh + Qexh) / (A * tau_star)),
            'Rt': lambda Qsh, Qexh: (Qsh + Qexh) / Q_aero,
            'Rs': lambda da_star, tau_star, Rt: Rt * da_star / tau_star * (
                1e3 * da_star / (18 * mu) * (da_star * dcc(da_star) + 2 * autils.cc(da_star))),
        }
        self.apply_functions(funcs)


def get_setpoint(prop, *args):
    """
    Generate PMA setpoints from name-value pairs (legacy interface to Setpoint).

    Example: sp, m_star = get_setpoint(prop, 'm_star', m_star, 'Rm', 3)
    If only one name-value pair is given, Rm = 3 is assumed.

    Returns
    -------
    sp : Setpoint
    m_star : np.ndarray
        Setpoint masses in kg.
    """
    if len(args) == 2:  # Default Rm = 3
        args = (*args, 'Rm', 3)
    sp = Setpoint(prop, **dict(zip(args[0::2], args[1::2])))
    return sp, sp.m_star


def get_resolution(m_star, omega, prop):
    """
    Evaluate the PMA resolution from the setpoint mass and angular speed.

    Parameters
    ----------
    m_star : array-like
        Setpoint mass in kg.
    omega : array-like
        Angular speed at gap center.
    prop : PMAProp
        Properties of the particle mass analyzer.

    Returns
    -------
    Rm : np.ndarray
        Resolution.
    m_max : np.ndarray
        Approximate upper end of non-diffusing transfer function.
    """
    m_star, omega = np.broadcast_arrays(np.atleast_1d(m_star), np.atleast_1d(omega))
    n_B = np.broadcast_to(get_nb(m_star, prop), m_star.shape)
    B_star, _, _ = autils.mp2zp(m_star, prop, 1, prop['T'], prop['p'])
    t0 = prop['Q'] / (m_star * B_star * (2 * np.pi * prop['L']) * omega ** 2 * prop['rc'] ** 2)

    # Solve m_rat^n_B * (m_rat - 1) = t0 for m_rat = m_max / m_star > 1.
    m_rat = np.zeros(m_star.shape)
    for ii in range(m_star.size):
        fun = lambda r: r ** n_B.flat[ii] * (r - 1) - t0.flat[ii]
        hi = 2.
        while fun(hi) < 0 and hi < 1e12:
            hi *= 2
        m_rat.flat[ii] = brentq(fun, 1, hi)

    Rm = 1 / (m_rat - 1)
    return Rm, m_star * m_rat


def get_nb(m_star, prop):
    """
    Evaluate the n_B constant (local slope of log mobility vs. log mass).
    """
    m_high = m_star * 1.001
    m_low = m_star * 0.999
    B_high, _, _ = autils.mp2zp(m_high, prop, 1, prop['T'], prop['p'])
    B_low, _, _ = autils.mp2zp(m_low, prop, 1, prop['T'], prop['p'])
    return np.log10(B_high / B_low) / np.log10(m_high / m_low)


#== DMA transfer function =========================================#
def dma(d_star, d, z, prop=None, opts=None):
    """
    Evaluate the DMA transfer function for integer charge states z.

    Parameters
    ----------
    d_star : array-like
        Setpoint diameters [nm] (or voltages [V] if opts['type'] == 'V').
    d : array-like
        Particle mobility diameters [nm].
    z : array-like
        Integer charge states.
    prop : DMAProp, optional
        DMA properties (see autils.props.dma). Flow rates may be vectors with
        the same length as d_star.
    opts : dict, optional
        - 'diffusion': bool, whether to include diffusion (default: True).
        - 'solver': 'fullydeveloped' (default), 'olfert', or 'buckley'.
        - 'type': 'd_star' (default) or 'V', the setpoint type.

    Returns
    -------
    Omega : np.ndarray
        Transfer function, shape (n_star, n, n_z).

    References
    ----------
    - Stolzenburg (1988); Sipkens (2018).
    - Some code adapted from Buckley et al. (2017) and Olfert group.
    """
    opts = {'solver': 'fullydeveloped', 'diffusion': True, 'type': 'd_star', **(opts or {})}
    solver = opts['solver']

    if prop is None:
        warnings.warn('Using default DMA dimensions and properties.')
        prop = props.dma()

    z = np.atleast_1d(z).ravel()
    d = _row(d) * 1e-9  # convert from nm to meters
    T, p = (None, None) if solver == 'buckley' else (prop['T'], prop['p'])
    Qc = _col(prop['Qc'])
    log_r = np.log(prop['R2'] / prop['R1'])

    #-- Parse setpoint input -----------------------------------------------#
    if opts['type'] == 'd_star':
        _, Zp_star = autils.dm2zp(_col(d_star) * 1e-9, 1, T, p)
        V = (Qc / ((2 * np.pi) * Zp_star * prop['L'])) * log_r
    elif opts['type'] == 'V':
        V = _col(d_star)  # input is actually voltage
        Zp_star = (Qc / ((2 * np.pi) * V * prop['L'])) * log_r
    else:
        raise ValueError(f"Unknown DMA setpoint type: '{opts['type']}'.")

    G_DMA = _col(_dma_G(prop, solver))

    #-- Loop through charge states and evaluate transfer function ----------#
    Omega = np.zeros((np.size(Zp_star), np.size(d), len(z)))
    for ii, zi in enumerate(z):
        Omega[:, :, ii] = _dma0(Zp_star, V, d, zi, prop, opts, G_DMA)

    return Omega


def _dma_G(prop, solver):
    """
    Compute the DMA diffusion parameter, G_DMA.
    """
    bet, dlt = np.broadcast_arrays(np.atleast_1d(prop['bet']).astype(float),
                                   np.atleast_1d(prop['del']).astype(float))
    gam = (prop['R1'] / prop['R2']) ** 2
    kap = prop['L'] / prop['R2']  # Stolzenburg Manuscript, Eq. 9

    if solver == 'buckley':  # plug flow (Stolzenburg, 1988)
        I_gamma = (0.25 * (1 - gam**2) * (1 - gam)**2 +
                   (5 / 18) * (1 - gam**3) * (1 - gam) * np.log(gam) +
                   (1 / 12) * (1 - gam**4) * np.log(gam)**2) / \
                  ((1 - gam) * (-0.5 * (1 + gam) * np.log(gam) - (1 - gam))**2)
        return 4 * (1 + bet)**2 / (1 - gam) * (I_gamma + (2 * (1 + bet) * kap)**(-2))

    elif solver in ['olfert', 'fullydeveloped']:
        def F(omega):  # fraction of flow inside radius omega (fully developed flow)
            return ((1 - omega)**2 * np.log(gam) / 2 / (1 - gam) + omega * np.log(omega) + (1 - omega)) / \
                   ((1 + gam) * np.log(gam) / 2 + (1 - gam))

        omega_a = np.zeros(bet.shape)
        omega_s = np.zeros(bet.shape)
        for ii in range(bet.size):
            b, dl = bet[ii], dlt[ii]
            omega_a[ii] = fsolve(lambda w: F(w) - b * (1 - dl) / 2 / (1 + b), 0.9)[0]
            omega_s[ii] = fsolve(lambda w: (1 - F(w)) - b * (1 + dl) / 2 / (1 + b), 0.3)[0]

        A = (-1 / 2 * (1 + gam) * np.log(gam) - (1 - gam))**(-1)
        I_gamma = lambda omega: A**2 / (1 - gam) * (
            -omega**2 * ((1 - gam) * np.log(omega) - (1 - omega) * np.log(gam))**2 / 2 +
            (omega**2 * (1 - gam) / 2 + omega**3 * np.log(gam) / 3) *
            ((1 - gam) * np.log(omega) - (1 - omega) * np.log(gam)) +
            (1 - omega**2) * (1 - gam)**2 / 4 +
            5 * (1 - omega**3) * (1 - gam) * np.log(gam) / 18 +
            (1 - omega**4) * (np.log(gam))**2 / 12
        )

        G_o_corr = (4 * (1 + bet)**2) * (I_gamma(omega_s) - I_gamma(omega_a)) / (1 - gam) + \
                   (omega_a - omega_s) / kap**2
        return G_o_corr * np.log(prop['R2'] / prop['R1'])

    raise ValueError(f"Unknown DMA solver: '{solver}'.")


def _dma0(Zp_star, V, d, z, prop, opts, G_DMA):
    """
    Evaluate the DMA transfer function for a single charge state.
    """
    kB = 1.38064852e-23  # Boltzmann constant [J/K]
    e = 1.6022e-19  # elementary charge [C]

    bet, dlt = _col(prop['bet']), _col(prop['del'])

    if opts['solver'] == 'buckley':
        B, Zp = autils.dm2zp(d, z)
    else:
        B, Zp = autils.dm2zp(d, z, prop['T'], prop['p'])

    Zp_tilde = Zp / Zp_star

    if opts['diffusion']:
        if opts['solver'] == 'buckley':
            D = kB * prop['T'] * B  # diffusion coefficient
            sigma = np.sqrt(G_DMA * 2 * np.pi * prop['L'] * D / _col(prop['Qc']))
        else:
            sigma_star = np.sqrt((kB * prop['T']) / (z * e * V) * G_DMA)
            sigma = np.sqrt(sigma_star**2 * Zp_tilde)

        epsilon = lambda x: x * erf(x) + np.exp(-x**2) / np.sqrt(np.pi)

        Omega = sigma / (np.sqrt(2) * bet * (1 - dlt)) * (
            epsilon((Zp_tilde - 1 - bet) / np.sqrt(2) / sigma) +
            epsilon((Zp_tilde - 1 + bet) / np.sqrt(2) / sigma) -
            epsilon((Zp_tilde - 1 - bet * dlt) / np.sqrt(2) / sigma) -
            epsilon((Zp_tilde - 1 + bet * dlt) / np.sqrt(2) / sigma)
        )

    else:
        Omega = 1 / (2 * bet * (1 - dlt)) * (
            np.abs(Zp_tilde - 1 + bet) +
            np.abs(Zp_tilde - 1 - bet) -
            np.abs(Zp_tilde - 1 + bet * dlt) -
            np.abs(Zp_tilde - 1 - bet * dlt)
        )

    Omega = np.maximum(Omega, 0)
    Omega[Omega < (1e-7 * np.max(Omega))] = 0

    return Omega


#== Charging ======================================================#
# Coefficients from Wiedensohler (1988), columns are z = -2, ..., 2.
_A_WIEDENSOHLER = np.array([
    [-26.3328, -2.3197, -0.0003, -2.3484, -44.4756],
    [35.9044, 0.6175, -0.1014, 0.6044, 79.3772],
    [-21.4608, 0.6201, 0.3073, 0.4800, -62.8900],
    [7.0867, -0.1105, -0.3372, 0.0013, 26.4492],
    [-1.3088, -0.1260, 0.1023, -0.1553, -5.7480],
    [0.1051, 0.0297, -0.0105, 0.0320, 0.5049]])

# Coefficients from Gopalakrishnan et al., columns are z = -2, ..., 2.
_A_GOPAL = {
    'conducting': np.array([
        [-45.405, -7.8696, -0.3880, -8.0157, -40.714],
        [20.049, 3.1036, 0.4545, 3.2536, 17.487],
        [-3.0570, -0.4557, -0.1634, -0.5018, -2.6146],
        [0.1534, 0.0187, 0.0091, 0.0223, 0.1282]]),
    'nonconducting': np.array([
        [-63.185, -16.801, -1.212, -16.704, -71.051],
        [26.833, 7.5947, 1.1068, 7.5438, 31.209],
        [-3.8723, -1.1975, -0.2934, -1.1938, -4.6696],
        [0.1835, 0.0590, 0.0169, 0.0589, 0.2301]]),
}


def charger(d, z=None, model='hybrid', T=298, opts=None):
    """
    Calculate the fraction of particles with a specific integer charge state.

    Parameters
    ----------
    d : array-like
        Particle diameter [nm].
    z : array-like, optional
        Integer particle charge states, default is 0, -1, ..., -6.
    model : str, optional
        Model to use:
        - 'hybrid' (default): Gopalakrishnan for |z| < 3, Wiedensohler otherwise.
        - 'fuchs': Fuchs limiting-sphere model with birth-death charging.
        - A string of 'g' (Gopalakrishnan) and 'w' (Wiedensohler) characters,
          either one per charge state or a single character for all.
    T : float, optional
        Temperature in Kelvin, default is 298 K.
    opts : dict, optional
        - 'conduction': 1 (default) for conducting particles, otherwise non-conducting.
        - 'eps': dielectric constant, for Fuchs model (default: 13.5).
        - 'nit': ion-time product [ion·s/m3], for Fuchs model (default: 1.01e13).

    Returns
    -------
    fn : np.ndarray
        Fraction of particles with each charge, shape (n_d, n_z).
    """
    opts = opts or {}

    if z is None:
        z = -np.arange(0, 7)  # Default charge states 0 to -6
    z = np.rint(np.asarray(z)).astype(int).reshape(-1, 1)  # column vector
    nz = z.shape[0]

    d = _row(d) * 1e-9  # convert from nm to m
    fn = np.zeros((nz, d.shape[1]))

    #-- Fuchs model ----------------------------------------------------#
    if model == 'fuchs':
        eps = opts.get('eps', 13.5)  # dielectric constant (default is from T. Johnson)
        nit = opts.get('nit', 1.01e13)  # ion·s/m3
        zmax = int(max(80, np.round(np.max(z) * 1.2)))
        print('Running Fuchs model:')
        for ii in tqdm(range(d.shape[1])):
            pz, _ = fuchs(d[0, ii], zmax, T, 1, nit, eps)
            fn[:, ii] = pz[z[:, 0]]
        autils.textdone()
        return fn.T

    #-- Gopalakrishnan / Wiedensohler models ---------------------------#
    if model == 'hybrid':
        model = ''.join(np.where(np.abs(z[:, 0]) < 3, 'g', 'w'))
    model = model.lower()
    if len(model) == 1:
        model = model * nz
    if len(model) != nz or any(c not in 'gw' for c in model):
        raise ValueError(f"Invalid charging model: '{model}'.")

    models = np.array(list(model))
    small_z = np.abs(z[:, 0]) < 3

    # Wiedensohler model (Wiedensohler, 1988; Gunn for |z| >= 3)
    ind = small_z & (models == 'w')
    if np.any(ind):
        log_d = np.log10(d * 1e9)
        exponent = sum(_A_WIEDENSOHLER[ii, z[ind] + 2] * log_d ** ii for ii in range(6))
        fn[ind, :] = 10 ** exponent
        fn[(np.abs(z) == 2) & (models == 'w')[:, None] & (d < 20e-9)] = 0  # outside range of fit

    ind = ~small_z & (models == 'w')
    if np.any(ind):
        e = 1.602177e-19  # elementary charge [C]
        epi = 8.85418e-12  # dielectric constant for air [F/m]
        kB = 1.38065e-23  # Boltzmann constant [J/K]
        Z_Z = 0.875  # Ion mobility ratio (Wiedensohler, 1988)
        c = 2 * np.pi * epi * kB * T * d / e ** 2  # variance of the charge distribution
        fn[ind, :] = 1 / np.sqrt(2 * np.pi * c) * np.exp(-(z[ind] - c * np.log(Z_Z)) ** 2 / (2 * c))
        fn[ind[:, None] & (d < 69.78e-9)] = 0
        fn[fn <= 6e-5] = 0

    # Gopalakrishnan model, |z| < 3
    ind = small_z & (models == 'g')
    if np.any(ind):
        a = _A_GOPAL['conducting' if opts.get('conduction', 1) == 1 else 'nonconducting']
        log_d = np.log(d * 1e9)
        exponent = sum(a[ii, z[ind] + 2] * log_d ** ii for ii in range(4))
        fn[ind, :] = np.exp(exponent)

    return fn.T


def mean_charge(fn, z):
    """
    Average charge given charge fractions fn (n_d x n_z) for charge states z.
    """
    z = _row(z)
    return np.sum(fn * z, axis=1) / np.sum(fn, axis=1)


#-- Fuchs charging model ---------------------------------------------#
def fuchs(d, zmax, T, P, nit, eps):
    """
    Fuchs limiting-sphere charging for a single diameter d [m].
    Returns the charge distribution and mean charge.
    """
    b = fuchs_sub(zmax, T, d, P, eps)
    init_dist = ecd(d, T, zmax)  # equilibrium charge distribution
    Z = birth_death(b, nit, init_dist)

    dist = Z[-1, 1:]
    probs = dist / np.sum(dist)

    # Remove negative probabilities due to rounding
    probs[probs < 0] = 0

    zmean = np.sum((np.arange(len(probs)) * probs))

    return probs, zmean


def fuchs_sub(nmax, T, dp, P, epsilon):
    """
    Combination coefficients from Fuchs limiting-sphere theory.
    """
    e, kB, KE, N_A = _FUCHS_CONSTANTS
    a = dp / 2  # convert particle diameter to radius in meters

    # ION PROPERTIES
    mi = 0.109  # ionic molecular weight (kg/mol)
    mg = 0.029  # air molecular weight (kg/mol)
    Z = 0.00014  # electrical mobility of ion (m^2/Vs)
    Zi = Z / P  # electrical mobility at pressure P
    D = kB * T * Zi / e  # diffusion coefficient (m^2/s)
    ci = np.sqrt(8 * kB * T * N_A / np.pi / mi)  # mean speed of ions (m/s)
    li = 1.329 * Zi / e * np.sqrt(kB * T * mi * mg / (mi + mg) / N_A)  # ionic mean free path

    K = (epsilon - 1) / (epsilon + 1)

    # Limiting sphere radius
    delta = (a**3) / (li**2) * ((1/5) * ((1 + li/a)**5) -
                                (1/3) * (1 + (li**2) / (a**2)) * ((1 + li/a)**3) +
                                (2/15) * ((1 + (li**2) / (a**2))**(5/2)))

    # Numerical integration for PSI
    n = np.arange(nmax)  # charge state array
    r = np.arange(delta, a, -a / 1000)  # spatial array from delta to particle radius

    def int_fun(y, x):  # inherit remaining properties
        if x == 0:
            return np.ones_like(n) * np.finfo(np.float64).max  # handle inf values
        r = a / x
        pot = KE * (e**2) * ((n / r) - K * ((a**3) / (2 * (r**2) * (r**2 - (a**2)))))
        return np.exp(pot / kB / T)

    PSI = odeint(int_fun, np.zeros_like(n), np.linspace(a/delta/1000, a/delta, 800))[-1]

    pot1 = KE * (e**2) * ((n[np.newaxis].T / delta) - K * ((a**3) / (2 * (delta**2) * (delta**2 - (a**2)))))
    pot2 = KE * (e**2) * ((n[np.newaxis].T / r[np.newaxis]) - K * ((a**3) / (2 * (r**2) * (r**2 - (a**2)))))
    impfac = (r**2) * (1 + (2/(3 * kB * T)) * (pot1 - pot2))

    bmsqrd = np.min(impfac, axis=1)
    gam = bmsqrd / delta**2
    valid_gam = (gam > 0) & (gam <= 1)

    pot_d = KE * (e**2) * ((n[valid_gam] / delta) - K * (a**3 / (2 * delta**2 * (delta**2 - (a**2)))))
    b = np.zeros_like(gam)
    b[valid_gam] = ((4 * np.pi * a * D) /
                    ((4 * D * a / (gam[valid_gam] * ci * delta**2)) *
                    np.exp(pot_d / kB / T) + PSI[valid_gam]))

    return b


def ecd(d, T, nmax):
    """
    Equilibrium charge distribution.
    """
    e, kB, KE, _ = _FUCHS_CONSTANTS
    partition = np.sqrt(np.pi) / np.sqrt((KE * e**2) / (d * kB * T))
    n = np.arange(1, nmax+1)
    return np.exp(-KE * (e**2) * n**2 / (d * kB * T)) / partition


def birth_death(b, nit_total, dist):
    """
    Fraction of charged particles according to the (Boisdron and Brock, 1970,
    Eqn 18) birth-and-death model. The model can be used with combination
    coefficients (b) determined by any models available in the literature
    (cont., fm, and trans. regime).
    """
    nit = np.arange(0, nit_total + 1e11, 1e11)

    def charge(y, t):
        dy = np.zeros_like(y)
        dy[0] = -b[0] * y[0]
        dy[1:] = b[:-1] * y[:-1] - b[1:] * y[1:]
        return dy

    Y = odeint(charge, dist, nit)
    return np.column_stack((nit, Y))


#== PMA transfer functions ========================================#
def pma(sp, m, d=None, z=None, prop=None, opt=None):
    """
    Evaluate the particle mass analyzer (PMA) transfer function.

    Parameters
    ----------
    sp : Setpoint
        PMA setpoints.
    m : array-like
        Particle masses [fg].
    d : array-like, optional
        Particle mobility diameters [nm]. If not given, the mass-mobility
        relation in prop is used.
    z : array-like, optional
        Charge states. Defaults to [1, 2, 3, 4].
    prop : PMAProp, optional
        Properties of the PMA. Defaults to the properties stored in sp.
    opt : str, optional
        Solver: '1C' (default, Taylor series solution about rc without diffusion),
        '1C_diff', '1S', 'W1', or 'W1_diff'.

    Returns
    -------
    Lambda : np.ndarray
        Transfer function, shape (n_setpoints, n, n_z).
    """
    if opt is None:
        opt = '1C'
    if opt not in _PMA_METHODS:
        raise ValueError(f"Unknown PMA solver '{opt}'. Options: {list(_PMA_METHODS)}.")
    fun = _PMA_METHODS[opt]

    if prop is None:
        prop = sp.prop

    if z is None:
        z = np.arange(1, 5)  # Default charge states [1, 2, 3, 4]
    z = np.atleast_1d(z).ravel()

    m = _row(m) * 1e-18  # fg to kg
    d = None if d is None else _row(d) * 1e-9  # nm to m

    Lambda = np.zeros((sp.n, m.size, len(z)))
    for ii, zi in enumerate(z):
        Lambda[:, :, ii], _ = fun(sp, m, d, zi, prop)

    return Lambda


def parse_inputs(sp, m, d, z, prop):
    """
    Calculate parameters used by the PMA transfer functions.

    Parameters:
        sp (Setpoint): PMA setpoints.
        m (np.ndarray): Particle mass [kg], row vector.
        d (np.ndarray): Particle mobility diameter [m], row vector, or None.
        z (int): Integer charge state.
        prop (PMAProp): Properties of the particle mass analyzer.

    Returns:
        tau (np.ndarray): Product of mechanical mobility and particle mass.
        C0 (np.ndarray): Electrostatic force summary parameter.
        D (np.ndarray): Diffusion coefficient.
        rs (np.ndarray): Equilibrium radius.
    """
    if z is None:
        z = 1  # If integer charge is not specified, use z = 1
    e = 1.60218e-19  # elementary charge [C]
    q = z * e  # Particle charge

    #-- Evaluate mechanical mobility -----------------------------------------#
    if d is None:
        # If mobility diameter is not specified, use mass-mobility relation
        print('Invoking mass-mobility relation to determine Zp.')
        B, _, _ = autils.mp2zp(m, prop, z, prop['T'], prop['p'])
    else:
        B, _ = autils.dm2zp(d, z, prop['T'], prop['p'])

    #-- Evaluate output parameters -------------------------------------------#
    tau = B * m
    D = prop['D'](B)  # Diffusion as a function of mechanical mobility

    # Calculate recurring C0 parameter
    C0 = sp['V'] * q / np.log(1 / prop['r_hat'])

    #-- Calculate equilibrium radius -----------------------------------------#
    alpha, beta = sp['alpha'], sp['beta']
    C0_over_m = C0 / m
    with np.errstate(invalid='ignore'):  # sqrt() occasionally negative values
        r_m = (np.sqrt(C0_over_m) - np.sqrt(C0_over_m - 4 * alpha * beta)) / (2 * alpha)
        r_p = (np.sqrt(C0_over_m) + np.sqrt(C0_over_m - 4 * alpha * beta)) / (2 * alpha)

    # Determine which root is closer to the centerline radius
    bo = np.abs(r_m - prop['rc']) > np.abs(r_p - prop['rc'])
    bo[r_m == 0] = True  # Avoid zero values for APM case
    rs = np.where(bo, r_p, r_m)

    # Zero out cases where no equilibrium radius exists (removing complex numbers)
    rs[C0_over_m < 4 * alpha * beta] = 0

    return tau, C0, D, rs


def _pma_nodiff(G0, prop):
    """
    Transfer function from the map G0 (final -> initial radial position), without diffusion.
    """
    ra = np.clip(G0(prop['r1']), prop['r1'], prop['r2'])
    rb = np.clip(G0(prop['r2']), prop['r1'], prop['r2'])
    return (rb - ra) / (2 * prop['half_gap'])


def _pma_diff(G0, sig, prop):
    """
    Transfer function from the map G0 (final -> initial radial position),
    with diffusive spreading parameter sig.
    """
    def kap(G, r):
        rho = (G - r) / (np.sqrt(2) * sig)
        with np.errstate(over='ignore'):  # divide occasionally overflows
            return (G - r) * erf(rho) + sig * np.sqrt(2 / np.pi) * np.exp(-rho ** 2)

    G1, G2 = G0(prop['r1']), G0(prop['r2'])
    K22 = kap(G2, prop['r2'])
    K21 = kap(G2, prop['r1'])
    K12 = kap(G1, prop['r2'])
    K11 = kap(G1, prop['r1'])
    Lambda = -1 / (4 * prop['half_gap']) * (K22 - K12 - K21 + K11)

    Lambda[K22 > 1e2] = 0  # remove cases with large values out of error fun. eval.
    Lambda[np.absolute(Lambda) < 1e-10] = 0  # remove cases with roundoff error

    return Lambda


def _pma_sig(sp, m, d, z, prop):
    """
    Diffusive spreading parameter.
    """
    _, _, D, _ = parse_inputs(sp, m, d, z, prop)
    return np.sqrt(2 * prop['L'] * D / prop['v_bar'])


def tfer_1S(sp, m, d, z, prop):
    """
    PMA transfer function, Case 1S. Returns Lambda and G0 (map from final to initial radial position).
    Inputs as for parse_inputs().
    """
    tau, _, _, rs = parse_inputs(sp, m, d, z, prop)
    lam = 2 * tau * (sp['alpha'] ** 2 - sp['beta'] ** 2 / (rs ** 4)) * prop['L'] / prop['v_bar']
    G0 = lambda r: rs + (r - rs) * np.exp(-lam)
    return _pma_nodiff(G0, prop), G0


def tfer_1C(sp, m, d, z, prop):
    """
    PMA transfer function, Case 1C. Returns Lambda and G0 (map from final to initial radial position).
    Inputs as for parse_inputs().
    """
    tau, C0, _, _ = parse_inputs(sp, m, d, z, prop)
    rc = prop['rc']
    alpha, beta = sp['alpha'], sp['beta']

    # Taylor series expansion constants
    C3 = tau * (alpha ** 2 * rc + 2 * alpha * beta / rc + beta ** 2 / (rc ** 3) - C0 / (m * rc))
    C4 = tau * (alpha ** 2 - 2 * alpha * beta / (rc ** 2) - 3 * beta ** 2 / (rc ** 4) + C0 / (m * (rc ** 2)))

    def G0(r):
        with np.errstate(over='ignore'):  # exp() occasionally overflows
            return rc + (r - rc + C3 / C4) * np.exp(-C4 * prop['L'] / prop['v_bar']) - C3 / C4

    return _pma_nodiff(G0, prop), G0


def tfer_1C_diff(sp, m, d, z, prop):
    """
    PMA transfer function, Case 1C, with diffusion.
    """
    _, G0 = tfer_1C(sp, m, d, z, prop)
    return _pma_diff(G0, _pma_sig(sp, m, d, z, prop), prop), G0


def tfer_W1(sp, m, d, z, prop):
    """
    PMA transfer function, Case W1. Returns Lambda and G0 (map from final to initial radial position).
    Inputs as for parse_inputs().
    """
    tau, C0, _, rs = parse_inputs(sp, m, d, z, prop)
    lam = 2 * tau * (sp['alpha'] ** 2 - sp['beta'] ** 2 / (rs ** 4)) * prop['L'] / prop['v_bar']
    omega1 = sp['omega1']
    G0 = lambda r: 1 / (omega1 * np.sqrt(m)) * \
                   np.sqrt((m * omega1 ** 2 * r ** 2 - C0) * np.exp(-lam) + C0)
    return _pma_nodiff(G0, prop), G0


def tfer_W1_diff(sp, m, d, z, prop):
    """
    PMA transfer function, Case W1, with diffusion.
    """
    _, G0 = tfer_W1(sp, m, d, z, prop)
    return _pma_diff(G0, _pma_sig(sp, m, d, z, prop), prop), G0


_PMA_METHODS = {
    '1S': tfer_1S,
    '1C': tfer_1C,
    '1C_diff': tfer_1C_diff,
    'W1': tfer_W1,
    'W1_diff': tfer_W1_diff,
}


#== AAC transfer function =========================================#
def calc_d_star(tau_star, mu):
    """
    Compute the aerodynamic diameter [m] from the relaxation time tau_star [s].
    """
    tau_star = np.atleast_1d(tau_star)

    def fun(log_d, t):
        d = np.exp(log_d)
        return np.log(autils.cc(d) * 1e3 * d ** 2 / (18 * mu)) - np.log(t)

    d_star = [np.exp(brentq(fun, np.log(1e-10), np.log(1e-2), args=(t,))) for t in tau_star.ravel()]
    return np.reshape(d_star, tau_star.shape)


def _da2dm(da, prop):
    """
    Mobility diameter [m] from aerodynamic diameter [m] using the mass-mobility
    relation in prop. Inverts autils.dm2da by interpolation, which is more
    robust than autils.da2dm over a wide size range.
    """
    dm_grid = np.logspace(-9, -3, 3000)  # 1 nm to 1 mm
    da_grid = autils.dm2da(dm_grid, prop)
    return np.exp(np.interp(np.log(da), np.log(da_grid), np.log(dm_grid)))


def _aac_scan_consts(prop, Qsh):
    """
    Constants for scanning AAC (limited-trajectory model; Johnson et al.).
    prop['omega_s'] is the initial angular speed, prop['omega_e'] the final
    angular speed, and prop['tsc'] the scan time.
    """
    rr = prop['r1'] / prop['r2']
    tau_sc = prop['tsc'] / (2 * np.log(prop['omega_e'] / prop['omega_s']))
    tf = (np.pi * prop['L'] * (prop['r2']**2 - prop['r1']**2)) / (prop['Qa'] + Qsh)  # Johnson et al., Eq. 13
    c_sc = prop['omega_s']**2 * tau_sc * (1 - np.exp(-tf / tau_sc))
    gam = (prop['Qa'] + Qsh - prop['Qs'] * (1 - rr ** 2)) / (prop['Qa'] + Qsh - Qsh * (1 - rr ** 2))
    c_tau_star = 1 / (2 * c_sc) * (np.log(1. / rr) + 1/2 * np.log(gam))
    return tau_sc, c_sc, c_tau_star


def aac(sp, da, prop=None, opts=None, dm=None):
    """
    Evaluate the aerodynamic aerosol classifier (AAC) transfer function.

    Parameters
    ----------
    sp : Setpoint or array-like
        AAC setpoints, as a Setpoint (type='aac') or as an array of:
        - da_star [nm], if opts['input'] == 'd_star' (default),
        - omega [rad/s], if opts['input'] == 'omega', or
        - classifier exit time [s], if opts['input'] == 'time' (scanning only).
        Array inputs use the flows in prop.
    da : array-like
        Particle aerodynamic diameters [nm].
    prop : AACProp, optional
        AAC properties. Defaults to the properties stored in sp.
    opts : dict, optional
        - 'model': 'ps' / 'particle-streamline' (default) or 'lt' / 'limited-trajectory'.
        - 'scan': whether the classifier is scanning (default: False; 'lt' only).
        - 'diffusion': whether to include diffusion losses (default: True; 'ps' only).
        - 'ideal': if True, ignore transmission efficiency and transfer function
          broadening (default: False; 'ps' only).
        - 'input': setpoint type for array inputs (see sp).
    dm : array-like, optional
        Particle mobility diameters [nm], used for diffusion. If not given,
        uses the mass-mobility relation in prop if available (else, dm = da).

    Returns
    -------
    Lambda : np.ndarray
        Transfer function, shape (n_setpoints, n).
    """
    opts = {'input': 'd_star', 'scan': False, 'model': 'ps', 'ideal': False,
            'diffusion': True, **(opts or {})}

    if prop is None:
        if not isinstance(sp, Setpoint):
            raise ValueError('AAC properties (prop) are required for array setpoint inputs.')
        prop = sp.prop

    #-- Interpret setpoint ---------------------------------------------------#
    if not isinstance(sp, Setpoint):
        flows = {'Qsh': prop['Qsh'], 'Qexh': prop['Qexh']}
        if opts['input'] == 'omega':
            sp = Setpoint(prop, type='aac', omega=sp, **flows)
        elif opts['input'] == 'time':
            if not opts['scan']:
                raise ValueError("opts['input'] = 'time' requires a scanning classifier.")
            tau_sc, _, c_tau_star = _aac_scan_consts(prop, prop['Qsh'])
            sp = Setpoint(prop, type='aac', tau_star=c_tau_star * np.exp(-np.asarray(sp) / tau_sc), **flows)
        else:
            sp = Setpoint(prop, type='aac', da_star=np.asarray(sp) * 1e-9, **flows)

    tau_star, omega, Qsh, Qexh = sp['tau_star'], sp['omega'], sp['Qsh'], sp['Qexh']

    mu = autils.mu(prop['T'], prop['p'])  # Gas viscosity [Pa*s]
    rr = prop['r1'] / prop['r2']  # Ratio of radii
    bet = (prop['Qs'] + prop['Qa']) / (Qsh + Qexh)
    dlt = prop['del']

    # Relaxation time for da input
    da = _row(da) * 1e-9  # nm to m
    tau = autils.cc(da) * 1e3 * da ** 2 / (18 * mu)

    #-- Limited trajectory approach -------------------------------------------#
    if opts['model'] in ['lt', 'limited-trajectory']:
        if not opts['scan']:  # steady state
            tf = np.pi * prop['L'] * (prop['r2'] ** 2 - prop['r1'] ** 2) / (prop['Qa'] + Qsh)
            K = omega**2 * tf
        else:  # scanning
            tau_sc, c_sc, c_tau_star = _aac_scan_consts(prop, Qsh)
            tm = -tau_sc * np.log(tau_star / c_tau_star)  # classifier exit time
            K = c_sc * np.exp(tm / tau_sc)

        f1 = (prop['Qa'] + Qsh * rr**2 -
              np.exp(-2 * tau * K) * (prop['Qa'] + Qsh - prop['Qs'] * (1 - rr**2))) / \
             (prop['Qa'] * (1 - rr**2))
        f2 = (prop['Qa'] + Qsh) / prop['Qa'] * (np.exp(-2 * tau * K) - rr**2) / (1 - rr**2)
        f3 = prop['Qs'] / prop['Qa'] * np.ones_like(f1)

        return np.maximum(0, np.minimum(np.minimum(f1, f2), np.minimum(f3, 1)))

    #-- Particle streamline approach ------------------------------------------#
    elif opts['model'] in ['ps', 'particle-streamline']:
        # Transmission constants (Johnson, 2018)
        lambda_e = 0.8  # classifier entrance/exit transmission efficiency
        L_eff = 46  # length of a circular tube with the same diffusion deposition as the classifier

        # Diffusion properties
        if opts['diffusion']:
            if dm is not None:
                dm = _row(dm) * 1e-9  # nm to m
            elif 'm0' in prop:
                dm = _da2dm(da, prop)
            else:
                warnings.warn('Mass-mobility information not given for AAC transfer function. '
                              'Assuming dm = da for diffusion.')
                dm = da
            B, _ = autils.dm2zp(dm, 0, prop['T'], prop['p'])  # compute mobility
            kB = 1.3806488e-23  # Boltzmann constant [J/K]
            D = kB * prop['T'] * B  # diffusion coefficient
        else:  # neglect diffusion
            D = np.zeros_like(da)

        # Transfer width using empirical correlation
        if not opts['ideal']:
            del_dep = (L_eff * D) / prop['Qa']  # deposition parameter
            lambda_d = np.where(
                del_dep >= 0.007,
                0.891 * np.exp(-11.5 * del_dep) + 0.0975 * np.exp(-70.1 * del_dep) +
                0.0325 * np.exp(-179 * del_dep),
                1 - 5.50 * del_dep**(2/3) + 3.77 * del_dep + 0.814 * del_dep**(4/3))
            lambda_tf = lambda_e * lambda_d  # total transmission efficiency

            a, b, c = -1.73, -0.0316, 1.999
            mu_tf = a * (da * 1e9)**b + c
        else:
            lambda_tf = 1
            mu_tf = 1

        A0 = (lambda_tf * (mu_tf**2)) / (2 * bet)
        B0 = bet / mu_tf

        tau_norm = tau / tau_star

        return A0 * (np.abs(tau_norm - (1 + B0)) +
                     np.abs(tau_norm - (1 - B0)) -
                     np.abs(tau_norm - (1 + B0 * dlt)) -
                     np.abs(tau_norm - (1 - B0 * dlt)))

    raise ValueError(f"Unknown AAC model: '{opts['model']}'.")


#== Other transfer functions ======================================#
def _centers2edges(s):
    """
    Bin edges from (uniformly-spaced) bin centers.
    """
    ds = np.diff(s)
    return np.concatenate([[s[0] - ds[0] / 2], (s[1:] + s[:-1]) / 2, [s[-1] + ds[-1] / 2]])


def bin(s_star, s, mode='log'):
    """
    Evaluate equivalent kernel/transfer functions for binned data.

    Parameters
    ----------
    s_star : array-like
        Data bin centers.
    s : array-like
        Reconstruction bin centers.
    mode : str, optional
        'log' (default) for bins that are uniform in log space, or 'linear'.

    Returns
    -------
    A : np.ndarray
        Kernel, shape (n_star, n).
    """
    s_star = np.ravel(s_star).astype(float)
    s = np.ravel(s).astype(float)

    if mode == 'log':
        s_star = np.log(s_star)
        s = np.log(s)

    e_star = _centers2edges(s_star)
    e_s = _centers2edges(s)

    # Overlap between data and reconstruction bins
    overlap = np.maximum(np.minimum(e_star[1:, None], e_s[None, 1:]) -
                         np.maximum(e_star[:-1, None], e_s[None, :-1]), 0)

    # Fraction of each reconstruction bin in each data bin, multiplied by data bin width (~ integration)
    return overlap / np.diff(e_s)[None, :] * np.diff(e_star)[:, None]


def elpi(da, prop=None):
    """
    Compute kernel/transfer function for ELPI+ based on Järvinen et al. (2014).

    Parameters
    ----------
    da : array-like
        Aerodynamic diameters [nm].
    prop : dict, optional
        ELPI+ properties (d50 and s50). Defaults to props.elpi().
        Cutoff diameters are given by prop['d50'].

    Returns
    -------
    K : np.ndarray
        Kernel, shape (n_stages, n).
    """
    if prop is None:
        prop = props.elpi()

    d50 = np.asarray(prop['d50'], dtype=float)
    s50 = np.asarray(prop['s50'], dtype=float)
    da = np.ravel(da).astype(float)

    K = np.zeros((len(d50), len(da)))
    B = np.zeros(len(da))

    # Loop through stages in reverse to compute the kernel
    for ii in range(len(d50) - 1, -1, -1):
        En = 1 / (1 + (d50[ii] / da) ** (2 * s50[ii]))  # stage collection efficiency
        K[ii, :] = En - B
        B = 1 - (1 - B) * (1 - En)

    K[K < 0] = 0  # ensure non-negativity of kernel

    return K


def tri(s_star, s, R, z=None):
    """
    Evaluate a triangular transfer function from a setpoint and resolution.

    Parameters
    ----------
    s_star : array-like or Setpoint
        Setpoints. If a PMA Setpoint, s_star = m_star [kg] and the
        resolution is taken from the setpoint.
    s : array-like
        Evaluation points (same units as s_star).
    R : array-like or float
        Resolution(s). For a Setpoint input, R is instead the mass-mobility
        exponent, used to scale the resolution with charge state.
    z : array-like, optional
        Charge states (Setpoint input only). Defaults to [1].

    Returns
    -------
    Lambda : np.ndarray
        Shape (n_star, n) for array inputs, or (n_star, n, n_z) for Setpoint inputs.
    """
    s = _row(s)

    if isinstance(s_star, Setpoint):  # PMA setpoint case
        zet = R
        R0 = s_star['Rm']
        m_star = s_star['m_star']
        z = [1] if z is None else np.atleast_1d(z).ravel()

        Lambda = np.zeros((s_star.n, s.size, len(z)))
        for ii, zi in enumerate(z):
            with np.errstate(divide='ignore', invalid='ignore'):  # e.g., for z = 0
                Lambda[:, :, ii] = _tri0(m_star * zi, s, R0 * zi ** (1 / zet))
        return Lambda

    s_star = _col(s_star)
    R = np.broadcast_to(_col(R), s_star.shape) if np.size(R) > 1 else R * np.ones_like(s_star)
    return _tri0(s_star, s, R)


def gauss(s_star, s, sig, mode='peak'):
    """
    Evaluate a Gaussian transfer function (no charging), e.g., for instruments
    where the measured quantity is broadened by a normally-distributed error
    (such as single-particle ICP-MS).

    Parameters
    ----------
    s_star : array-like
        Setpoints / centers of the Gaussian (e.g., measured mass).
    s : array-like
        Evaluation points, same units as s_star (e.g., particle mass).
    sig : array-like or float
        Standard deviation(s) of the Gaussian, same units as s. Either a scalar
        or one value per setpoint.
    mode : str, optional
        'peak' (default) scales the function to a maximum of 1 (analogous to
        tfer.tri), 'pdf' returns a normalized PDF in s_star (units of 1/[s]).

    Returns
    -------
    Lambda : np.ndarray
        Transfer function, shape (n_star, n).
    """
    s = _row(s)
    s_star = _col(s_star)
    sig = _col(sig) if np.size(sig) > 1 else float(sig)

    Lambda = np.exp(-(s - s_star) ** 2 / (2 * sig ** 2))
    if mode == 'pdf':
        Lambda = Lambda / (np.sqrt(2 * np.pi) * sig)
    elif mode != 'peak':
        raise ValueError(f"Unknown mode: '{mode}'.")

    return Lambda


def _tri0(s_star, s, R):
    """
    Triangular transfer function for setpoints s_star (column), points s (row), and resolution R.
    """
    s_max = s_star * (1 / R + 1)
    s_del = s_max - s_star
    s_min = 2 * s_star - s_max

    return np.where(
        s <= s_star,
        np.where(s > s_min, (s - s_min) / s_del, 0),
        np.where(s < s_max, (s_star - s) / s_del + 1, 0)
    )
