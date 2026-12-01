r"""
=================================
Solvers (:mod:`structfea.solver`)
=================================

.. currentmodule:: structfea.solver

Solvers for the matrices and vectors that the elements of this package
assemble, all available from the ``structfea.solver`` namespace:

- linear static solution, :mod:`structfea.solver.static`: :func:`.solve` and
  :func:`.linear_static`;
- linear static analysis of unsupported structures with inertia relief,
  :mod:`structfea.solver.inertia_relief`: :func:`.apply_inertia_relief`;
- linear and non-linear static analyses of a model given by callables,
  :mod:`structfea.solver.analysis`: :class:`.Analysis`, with the Newton-Raphson
  method, full or modified and with an optional line search,
  :mod:`structfea.solver.newton_raphson`, and the arc-length methods of Riks
  and of Crisfield, :mod:`structfea.solver.arc_length`; configuration- and
  load-factor-dependent loads, :mod:`structfea.solver.callbacks`, and
  prescribed displacements imposed exactly, :class:`.FreeDofs`;
- Crisfield's convergence criterion, the default of the non-linear
  solvers, :mod:`structfea.solver.convergence`: :func:`.crisfield_weights` and
  :func:`.crisfield_zeta`;
- eigenvalue analyses, :mod:`structfea.solver.eigen`: :func:`.linear_buckling`,
  :func:`.natural_frequency` and, for damped systems,
  :func:`.complex_frequency`, with the helpers
  :func:`.diagonal_preconditioner`, :func:`.estimate_cayley_sigma`,
  :func:`.is_positive_definite` and :func:`.check_eigenpairs`, for
  symmetric and unsymmetric matrices, with the sparse solvers first and a
  dense solver as a last resort, :class:`.DenseFallbackWarning`;
- the cap of ARPACK's ``ncv`` against the faulty ``dsteqr`` of some Intel
  MKL versions, :mod:`structfea.solver.arpackutils`;
- sparse matrix utilities, :mod:`structfea.solver.sparseutils`:
  :func:`.check_null_rows_cols` and :func:`.is_symmetric`.

The matrices given to the solvers are those of the free degrees-of-freedom,
e.g. ``KC0uu = KC0[bu, :][:, bu]``: a null row or column of the stiffness
matrix, a degree-of-freedom without stiffness, raises a
:class:`numpy.linalg.LinAlgError` naming the degrees-of-freedom, see
:func:`.check_null_rows_cols`. A symmetric stiffness matrix that is not
positive definite, e.g. with insufficient boundary conditions, a mechanism
or re-entrant elements, raises a :class:`numpy.linalg.LinAlgError` that
says so, with the likely causes, in :func:`.linear_buckling`,
:func:`.linear_static` and the linear :meth:`.Analysis.static`, and the
``RuntimeError`` of :func:`.natural_frequency` starts with that diagnosis
when its solvers fail.

The log messages of the non-linear static analyses are printed by
:mod:`structfea.solver.logger`, unless ``silent=True``.

"""
from .eigen import (DenseFallbackWarning, diagonal_preconditioner,
                    estimate_cayley_sigma, is_positive_definite,
                    check_eigenpairs, linear_buckling, natural_frequency,
                    complex_frequency)
from .static import solve, linear_static
from .inertia_relief import apply_inertia_relief
from .analysis import Analysis, FreeDofs
from .convergence import crisfield_weights, crisfield_zeta
from .sparseutils import check_null_rows_cols, is_symmetric

__all__ = ['DenseFallbackWarning', 'diagonal_preconditioner', 'estimate_cayley_sigma',
           'is_positive_definite', 'check_eigenpairs', 'linear_buckling',
           'natural_frequency', 'complex_frequency', 'solve', 'linear_static', 'apply_inertia_relief', 'Analysis',
           'FreeDofs', 'crisfield_weights', 'crisfield_zeta',
           'check_null_rows_cols', 'is_symmetric']
