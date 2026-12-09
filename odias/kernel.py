
import numpy as np

from tfer import tfer


def apply_charging(Lambda_z, d, z, *args, **kwargs):
    """
    Weight a charge-resolved transfer function by charge fractions and sum over charge states.

    Parameters
    ----------
    Lambda_z : np.ndarray
        Transfer function, shape (n_star, n, n_z).
    d : np.ndarray
        Particle mobility diameters [nm], used for charging.
    z : np.ndarray
        Integer charge states.
    *args, **kwargs :
        Additional arguments passed to tfer.charger (e.g., model).

    Returns
    -------
    Lambda : np.ndarray
        Transfer function summed over charge states, shape (n_star, n).
    f_z : np.ndarray
        Charge fractions, shape (n, n_z).
    Lambda_z : np.ndarray
        Charge-weighted transfer function, shape (n_star, n, n_z).
    qbar : np.ndarray
        Average charge on particles (not on transmitted particles).
    """
    f_z = tfer.charger(d, z, *args, **kwargs)
    Lambda_z = Lambda_z * np.expand_dims(f_z, axis=0)
    return np.sum(Lambda_z, axis=2), f_z, Lambda_z, tfer.mean_charge(f_z, z)


def gen_pma(sp, m, d, z=None, prop=None, opt=None, **kwargs):
    """
    Bridging function used to evaluate particle mass analyzer (PMA) transfer function.

    Parameters:
    ----------
    sp : Setpoint
        PMA setpoints (see tfer.Setpoint or tfer.get_setpoint).
    m : float or np.ndarray
        Particle mass [fg].
    d : float or np.ndarray
        Particle mobility diameter [nm].
    z : np.ndarray, optional
        Integer charge state. If not provided, defaults to range(1, 5).
    prop : PMAProp, optional
        Device properties. Defaults to the properties stored in sp.
    opt : str, optional
        Alphanumeric code for transfer function evaluation method.
        If not provided, defaults to '1C'.
    **kwargs : Additional arguments passed to the `charger` function.

    Returns:
    -------
    Lambda : np.ndarray
        Transfer function.
    prop : PMAProp
        CPMA device settings.
    f_z : np.ndarray
        Charge fractions.
    Lambda_z : np.ndarray
        Transfer function with individual charge contributions, shape (n_star, n_z, n).
    qbar : np.ndarray
        Average charge on particles (not on transmitted particles).
    """
    if prop is None:
        prop = sp.prop

    if z is None:
        z = np.arange(1, 5)  # Default charge states [1, 2, 3, 4]

    Lambda_z = tfer.pma(sp, m, d, z, prop, opt)
    Lambda, f_z, Lambda_z, qbar = apply_charging(Lambda_z, d, z, **kwargs)

    return Lambda, prop, f_z, np.transpose(Lambda_z, (0, 2, 1)), qbar


def gen_smps(d_star, d, z=None, argin_dma=None, argin_z=None):
    """
    Evaluates the transfer function of a differential mobility analyzer (DMA), including charging.

    Parameters:
    ----------
    d_star : np.ndarray
        Setpoint mobility diameter [nm].
    d : np.ndarray
        Particle mobility diameter [nm].
    z : np.ndarray, optional
        Charge states, defaults to range(1, 5).
    argin_dma : DMAProp or list, optional
        Arguments for tfer.dma, after z (e.g., DMA properties).
    argin_z : list, optional
        Arguments for tfer.charger, after z (e.g., model).

    Returns:
    -------
    Omega : np.ndarray
        Transfer function.
    f_z : np.ndarray
        Charging fractions.
    Omega_z : np.ndarray
        Transfer function with individual charge contributions, shape (n_star, n_z, n).
    qbar : np.ndarray
        Average charge on particles.
    """
    if z is None:
        z = np.arange(1, 5)  # Default charge states

    Omega_z = tfer.dma(d_star, d, z, *_as_list(argin_dma))
    Omega, f_z, Omega_z, qbar = apply_charging(Omega_z, d, z, *_as_list(argin_z))

    return Omega, f_z, np.transpose(Omega_z, (0, 2, 1)), qbar


def _as_list(x):
    """
    Wrap optional arguments in a list.
    """
    if x is None:
        return []
    return x if isinstance(x, list) else [x]
