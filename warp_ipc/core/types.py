"""
Core type definitions for warp_ipc.

Mirrors py_ipc/core/types.py but using Warp types for GPU execution.
Reference: LibUIPC src/backends/cuda/type_define.h
"""

import warp as wp
import warp.types as wpt

wp.init()

# Scalar type — float64 for IPC precision
WP_FLOAT = wp.float64

# Custom vector/matrix types for IPC
vec2d = wp.vec2d
vec3d = wp.vec3d
vec4i = wp.vec4i
vec3i = wp.vec3i
vec2i = wp.vec2i
mat33d = wp.mat33d
mat22d = wpt.matrix(shape=(2, 2), dtype=wp.float64)
vec6d = wpt.vector(length=6, dtype=wp.float64)
vec9d = wpt.vector(length=9, dtype=wp.float64)
vec12d = wpt.vector(length=12, dtype=wp.float64)
mat66d = wpt.matrix(shape=(6, 6), dtype=wp.float64)
mat99d = wpt.matrix(shape=(9, 9), dtype=wp.float64)
mat1212d = wpt.matrix(shape=(12, 12), dtype=wp.float64)
mat32d = wpt.matrix(shape=(3, 2), dtype=wp.float64)
mat93d = wpt.matrix(shape=(9, 3), dtype=wp.float64)

# Constants
EPS = 1e-20
D_HAT_DEFAULT = 0.01
KAPPA_DEFAULT = 1e8
