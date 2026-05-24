"""
Solver dispatch mixin: combines legacy BSR, unified PCG, and ABD-only solvers.
"""

from .solver_legacy import LegacySolverMixin
from .solver_unified import UnifiedSolverMixin
from .solver_abd import ABDSolverMixin


class SolverDispatchMixin(LegacySolverMixin, UnifiedSolverMixin, ABDSolverMixin):
    """Mixin: Solver dispatch — combines all solver backends.

    - LegacySolverMixin: BSR assembly + PCG/dense for mixed FEM/cloth/ABD scenes
    - UnifiedSolverMixin: Unified DOF-space PCG for all scene types
    - ABDSolverMixin: Reduced dense/PCG solvers for ABD-only scenes
    """
    pass
