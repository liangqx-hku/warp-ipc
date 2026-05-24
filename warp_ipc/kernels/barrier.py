"""
IPC Barrier function as Warp device functions and kernels.

The barrier prevents penetration by creating an energy barrier:
    B(D) = -κ(D - d̂²)² log(D / d̂²)   for D < d̂²
    B(D) = 0                           for D ≥ d̂²

where D is the squared distance, κ is stiffness, d̂ is activation distance.

Ports py_ipc/contact/barrier.py to GPU.
Reference: LibUIPC src/backends/cuda/contact_system/contact_models/ipc_*_contact.cu
"""

import warp as wp
from ..core.types import WP_FLOAT, vec3d, vec12d, mat33d

# Float64 constants
_ZERO = wp.constant(wp.float64(0.0))
_ONE = wp.constant(wp.float64(1.0))
_TWO = wp.constant(wp.float64(2.0))
_FOUR = wp.constant(wp.float64(4.0))
_EPS = wp.constant(wp.float64(1e-20))
_LARGE = wp.constant(wp.float64(1e20))


@wp.func
def barrier_function(D: wp.float64, d_hat_sq: wp.float64, kappa: wp.float64) -> wp.float64:
    """Evaluate B(D) = -κ(D - d̂²)² log(D / d̂²) for D < d̂².

    Args:
        D: Squared distance (must be > 0)
        d_hat_sq: Squared barrier activation distance (d̂²)
        kappa: Barrier stiffness

    Returns:
        Barrier energy B(D)
    """
    if D >= d_hat_sq:
        return _ZERO
    if D <= _EPS:
        return _LARGE * kappa

    diff = D - d_hat_sq
    log_term = wp.log(D / d_hat_sq)
    return kappa * diff * diff * log_term * (_ZERO - _ONE)


@wp.func
def barrier_gradient(D: wp.float64, d_hat_sq: wp.float64, kappa: wp.float64) -> wp.float64:
    """Compute dB/dD.

    dB/dD = -κ * [2(D - d̂²)log(D/d̂²) + (D - d̂²)²/D]

    Args:
        D: Squared distance
        d_hat_sq: Squared barrier activation distance
        kappa: Barrier stiffness

    Returns:
        Gradient dB/dD
    """
    if D >= d_hat_sq:
        return _ZERO
    if D <= _EPS:
        return _LARGE * kappa * (_ZERO - _ONE)

    diff = D - d_hat_sq
    log_term = wp.log(D / d_hat_sq)
    return kappa * (_TWO * diff * log_term + diff * diff / D) * (_ZERO - _ONE)


@wp.func
def barrier_hessian(D: wp.float64, d_hat_sq: wp.float64, kappa: wp.float64) -> wp.float64:
    """Compute d²B/dD².

    d²B/dD² = -κ * [2*log(D/d̂²) + 4*(D-d̂²)/D - (D-d̂²)²/D²]

    Args:
        D: Squared distance
        d_hat_sq: Squared barrier activation distance
        kappa: Barrier stiffness

    Returns:
        Hessian d²B/dD²
    """
    if D >= d_hat_sq:
        return _ZERO
    if D <= _EPS:
        return _LARGE * kappa

    u = D - d_hat_sq
    L = wp.log(D / d_hat_sq)
    term1 = _TWO * L
    term2 = _FOUR * u / D
    term3 = u * u / (D * D) * (_ZERO - _ONE)
    return kappa * (term1 + term2 + term3) * (_ZERO - _ONE)


# ─────────────────────────────────────────────────────────────────────
# Codim-IPC barrier with thickness (ξ)
#
# Reference: libuipc codim_ipc_contact.inl (KappaBarrier, dKappaBarrierdD, ddKappaBarrierddD)
# Reference: libuipc codim_thickness.h (D_range, is_active_D)
#
# B(D) = -κ * (D - ξ² - d̂² - 2d̂ξ)² * log((D - ξ²) / (d̂² + 2d̂ξ))
# Active range: ξ² < D < (ξ + d̂)²
# When ξ = 0, reduces to standard IPC barrier.
# ─────────────────────────────────────────────────────────────────────

@wp.func
def codim_D_lower(xi: wp.float64) -> wp.float64:
    """Lower bound of active range: ξ²."""
    return xi * xi


@wp.func
def codim_D_upper(xi: wp.float64, d_hat: wp.float64) -> wp.float64:
    """Upper bound of active range: (ξ + d̂)²."""
    u = xi + d_hat
    return u * u


@wp.func
def codim_is_active(D: wp.float64, xi: wp.float64, d_hat: wp.float64) -> wp.int32:
    """Check if D is in the active range [ξ², (ξ+d̂)²)."""
    lower = xi * xi
    upper = xi + d_hat
    upper = upper * upper
    if D > lower and D < upper:
        return 1
    return 0


@wp.func
def codim_barrier_function(D: wp.float64, kappa: wp.float64,
                           d_hat: wp.float64, xi: wp.float64) -> wp.float64:
    """Codim-IPC barrier: B = -κ(D - ξ² - d̂² - 2d̂ξ)² log((D-ξ²)/(d̂²+2d̂ξ))."""
    x0 = xi * xi
    x1 = d_hat * d_hat + _TWO * d_hat * xi
    D_shifted = D - x0
    upper = x0 + x1  # = (xi + d_hat)^2
    if D >= upper:
        return _ZERO
    if D_shifted <= _EPS:
        return _LARGE * kappa
    diff = D - x0 - x1
    log_term = wp.log(D_shifted / x1)
    return kappa * diff * diff * log_term * (_ZERO - _ONE)


@wp.func
def codim_barrier_gradient(D: wp.float64, kappa: wp.float64,
                           d_hat: wp.float64, xi: wp.float64) -> wp.float64:
    """dB/dD for codim-IPC barrier."""
    x0 = xi * xi
    x1 = D - x0
    x2 = d_hat * d_hat
    x3 = d_hat * xi
    x4 = x2 + _TWO * x3
    upper = x0 + x4
    if D >= upper:
        return _ZERO
    if x1 <= _EPS:
        return _LARGE * kappa * (_ZERO - _ONE)
    return kappa * (_TWO * (D - x0 - x4) * wp.log(x1 / x4) + (D - x0 - x4) * (D - x0 - x4) / x1) * (_ZERO - _ONE)


@wp.func
def codim_barrier_hessian(D: wp.float64, kappa: wp.float64,
                          d_hat: wp.float64, xi: wp.float64) -> wp.float64:
    """d²B/dD² for codim-IPC barrier."""
    x0 = xi * xi
    x1 = D - x0
    x2 = d_hat * d_hat
    x3 = d_hat * xi
    x4 = x2 + _TWO * x3
    upper = x0 + x4
    if D >= upper:
        return _ZERO
    if x1 <= _EPS:
        return _LARGE * kappa
    x5 = _TWO * kappa
    diff = D - x0 - x4
    return kappa * diff * diff / (x1 * x1) - x5 * wp.log(x1 / x4) - x5 * (_TWO * D - _TWO * x0 - _TWO * x2 - _FOUR * x3) / x1
