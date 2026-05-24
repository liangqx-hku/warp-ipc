#!/usr/bin/env python3
"""Convert C++ MATLAB-generated distance Hessian code to Warp @wp.func Python.

This script translates the MATLAB Symbolic Math Toolbox codegen output (C++ .inl files)
from libuipc into Warp-compatible @wp.func Python functions.

Source files (libuipc):
    src/backends/cuda/utils/distance/details/
        - point_point.inl   (PP: constant 6x6, handled inline)
        - point_edge.inl    (PE: H_PE3D, 9x9, 81 elements)
        - edge_edge.inl     (EE: H_EE, 12x12, 144 elements)
        - point_triangle.inl (PT: H_PT, 12x12, 144 elements)

Output:
    Raw Warp @wp.func functions for distance_hessian.py (stdout).
    The output needs manual additions: flag dispatch, SPD projection, etc.

Usage:
    python convert_hessian.py point_edge.inl edge_edge.inl point_triangle.inl > distance_hessian_raw.py

Key conversions:
    - C++ `pow(x, 3.0)` -> Python `(x * x * x)`
    - Float literals `2.0` -> `_TWO` (wp.constant for float64 safety in Warp)
    - Column-major `H[k]` -> row-major `H[k % N, k // N]` (Eigen is column-major)
    - Type declarations `T t17;` are skipped (Python doesn't need them)
    - `* -_TWO` in output must be manually replaced with `* _NEG_TWO`
      (Warp unary negation on wp.constant produces float32)
"""
import re
import sys


def extract_function(text, func_sig):
    """Extract function body between braces after the given signature."""
    idx = text.find(func_sig)
    if idx < 0:
        raise ValueError(f"Could not find: {func_sig}")
    brace_idx = text.index('{', idx)
    depth = 0
    body_start = None
    for i in range(brace_idx, len(text)):
        if text[i] == '{':
            depth += 1
            if depth == 1:
                body_start = i + 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return text[body_start:i]
    raise ValueError("Unmatched braces")


def join_multiline(lines):
    """Join lines that are continuations (don't end with ; or { or }).

    Special case: lines ending with '*/' (C comments) are treated as complete
    lines and not joined with the next line. This prevents comment text from
    swallowing the first assignment on the next line.
    """
    result = []
    current = ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                result.append(current)
                current = ""
            continue
        # Comments ending with */ are complete lines
        if stripped.endswith('*/'):
            if current:
                result.append(current)
                current = ""
            result.append(stripped)
            continue
        current = (current + " " + stripped) if current else stripped
        if stripped.endswith(';') or stripped.endswith('{') or stripped.endswith('}'):
            result.append(current)
            current = ""
    if current:
        result.append(current)
    return result


def convert_expr(expr):
    """Convert C++ expression to Warp-safe Python.

    Replacements:
        pow(x, 3.0) -> (x * x * x)
        2.0 -> _TWO, 1.0 -> _ONE, etc. (wp.constant for float64)
        +- -> - (clean up sign)
    """
    # Replace pow(x, 3.0) with (x * x * x)
    expr = re.sub(r'pow\((\w+),\s*3\.0\)', r'(\1 * \1 * \1)', expr)
    # Replace standalone float literals
    expr = re.sub(r'\b(\d+)\.0\b', lambda m: {
        '0': '_ZERO', '1': '_ONE', '2': '_TWO', '3': '_THREE', '4': '_FOUR',
    }.get(m.group(1), m.group(0)), expr)
    # Clean up: +- -> -
    expr = expr.replace('+ -', '- ')
    return expr


def convert_body(body_text, n_size, output_name='H'):
    """Convert a C++ MATLAB codegen function body to Python lines.

    Args:
        body_text: Raw C++ function body text.
        n_size: Matrix dimension (9 for PE, 12 for EE/PT).
        output_name: Name of the output matrix variable (default 'H').

    Returns:
        List of indented Python lines.

    Column-major to (row, col):
        C++ Eigen stores column-major, so H[k] maps to H[k % N, k // N].
    """
    raw_lines = body_text.split('\n')
    joined = join_multiline(raw_lines)

    output = []
    for line in joined:
        stripped = line.strip().rstrip(';')
        if not stripped:
            continue
        # Skip comments
        if stripped.startswith('//') or stripped.startswith('/*') or stripped.startswith('*'):
            continue
        # Skip declarations like "T t17;"
        if re.match(r'^T\s+\w+\s*$', stripped):
            continue
        # Skip multi-var declarations like "T t17; T t18;"
        if re.match(r'^T\s+', stripped) and '=' not in stripped:
            continue
        # Skip braces
        if stripped in ('{', '}'):
            continue

        # Handle H[k] = expr  (column-major -> row,col)
        m = re.match(r'(\w+)\[(\d+)\]\s*=\s*(.*)', stripped)
        if m and m.group(1) == output_name:
            idx = int(m.group(2))
            expr = convert_expr(m.group(3))
            row = idx % n_size
            col = idx // n_size
            output.append(f'    {output_name}[{row}, {col}] = {expr}')
            continue

        # Handle variable assignment
        m = re.match(r'(\w[\w_]*)\s*=\s*(.*)', stripped)
        if m:
            var = m.group(1)
            expr = convert_expr(m.group(2))
            output.append(f'    {var} = {expr}')
            continue

        output.append(f'    # UNHANDLED: {stripped}')

    return output


def generate_pe_hessian(pe_text):
    """Generate _pe_dist_hess_pe3d Warp function from H_PE3D."""
    body = extract_function(pe_text, 'void H_PE3D')
    lines = convert_body(body, 9)

    header = '''
@wp.func
def _pe_dist_hess_pe3d(
    p: vec3d, e0: vec3d, e1: vec3d,
) -> mat99d:
    """PE distance squared Hessian (full PE case). Translated from libuipc H_PE3D."""
    v01 = p[0]; v02 = p[1]; v03 = p[2]
    v11 = e0[0]; v12 = e0[1]; v13 = e0[2]
    v21 = e1[0]; v22 = e1[1]; v23 = e1[2]
    H = mat99d()
'''
    return header + '\n'.join(lines) + '\n    return H\n'


def generate_ee_hessian(ee_text):
    """Generate _ee_dist_hess_ee4 Warp function from H_EE."""
    body = extract_function(ee_text, 'void H_EE')
    lines = convert_body(body, 12)

    header = '''
@wp.func
def _ee_dist_hess_ee4(
    ea0: vec3d, ea1: vec3d, eb0: vec3d, eb1: vec3d,
) -> mat1212d:
    """EE distance squared Hessian (full EE case). Translated from libuipc H_EE."""
    v01 = ea0[0]; v02 = ea0[1]; v03 = ea0[2]
    v11 = ea1[0]; v12 = ea1[1]; v13 = ea1[2]
    v21 = eb0[0]; v22 = eb0[1]; v23 = eb0[2]
    v31 = eb1[0]; v32 = eb1[1]; v33 = eb1[2]
    H = mat1212d()
'''
    return header + '\n'.join(lines) + '\n    return H\n'


def generate_pt_hessian(pt_text):
    """Generate _pt_dist_hess_pt4 Warp function from H_PT."""
    body = extract_function(pt_text, 'void H_PT')
    lines = convert_body(body, 12)

    header = '''
@wp.func
def _pt_dist_hess_pt4(
    p: vec3d, t0: vec3d, t1: vec3d, t2: vec3d,
) -> mat1212d:
    """PT distance squared Hessian (full PT case). Translated from libuipc H_PT."""
    v01 = p[0]; v02 = p[1]; v03 = p[2]
    v11 = t0[0]; v12 = t0[1]; v13 = t0[2]
    v21 = t1[0]; v22 = t1[1]; v23 = t1[2]
    v31 = t2[0]; v32 = t2[1]; v33 = t2[2]
    H = mat1212d()
'''
    return header + '\n'.join(lines) + '\n    return H\n'


def main():
    if len(sys.argv) < 4:
        print(f"Usage: {sys.argv[0]} point_edge.inl edge_edge.inl point_triangle.inl", file=sys.stderr)
        print("", file=sys.stderr)
        print("Reads libuipc MATLAB codegen .inl files and outputs Warp @wp.func code.", file=sys.stderr)
        print("", file=sys.stderr)
        print("Source files are in libuipc at:", file=sys.stderr)
        print("  src/backends/cuda/utils/distance/details/", file=sys.stderr)
        print("", file=sys.stderr)
        print("Post-processing needed:", file=sys.stderr)
        print("  1. Replace `* -_TWO` with `* _NEG_TWO` (Warp float32 bug)", file=sys.stderr)
        print("  2. Add flag dispatch wrappers (_pe_dist_hess, _ee_dist_hess, _pt_dist_hess)", file=sys.stderr)
        print("  3. Add SPD projection functions (_make_spd_6x6, _make_spd_9x9, _make_spd_12x12)", file=sys.stderr)
        sys.exit(1)

    pe_path = sys.argv[1]  # point_edge.inl
    ee_path = sys.argv[2]  # edge_edge.inl
    pt_path = sys.argv[3]  # point_triangle.inl

    with open(pe_path) as f:
        pe_text = f.read()
    with open(ee_path) as f:
        ee_text = f.read()
    with open(pt_path) as f:
        pt_text = f.read()

    print('"""')
    print('Distance Hessian functions for IPC barrier contact.')
    print('Auto-generated from libuipc MATLAB Symbolic Math Toolbox codegen.')
    print('')
    print('Reference: src/backends/cuda/utils/distance/details/')
    print('  - point_point.inl, point_edge.inl, edge_edge.inl, point_triangle.inl')
    print('"""')
    print('')
    print('import warp as wp')
    print('from ..core.types import vec3d, vec6d, vec9d, vec12d, mat33d, mat66d, mat99d, mat1212d')
    print('')
    print('_ZERO = wp.constant(wp.float64(0.0))')
    print('_ONE = wp.constant(wp.float64(1.0))')
    print('_TWO = wp.constant(wp.float64(2.0))')
    print('_THREE = wp.constant(wp.float64(3.0))')
    print('_FOUR = wp.constant(wp.float64(4.0))')
    print('_NEG_TWO = wp.constant(wp.float64(-2.0))')
    print('')
    print('')
    print('# ─────────────────────────────────────────────────────────────')
    print('# PP distance squared Hessian (constant 6x6 matrix)')
    print('# ─────────────────────────────────────────────────────────────')
    print('')
    print('@wp.func')
    print('def _pp_dist_hess(p0: vec3d, p1: vec3d) -> mat66d:')
    print('    """PP distance squared Hessian: constant [[2I, -2I], [-2I, 2I]]."""')
    print('    H = mat66d()')
    print('    for i in range(3):')
    print('        H[i, i] = _TWO')
    print('        H[i + 3, i + 3] = _TWO')
    print('        H[i, i + 3] = _NEG_TWO')
    print('        H[i + 3, i] = _NEG_TWO')
    print('    return H')
    print('')
    print('')
    print('# ─────────────────────────────────────────────────────────────')
    print('# PE distance squared Hessian (9x9, MATLAB codegen)')
    print('# ─────────────────────────────────────────────────────────────')
    print(generate_pe_hessian(pe_text))
    print('')
    print('# ─────────────────────────────────────────────────────────────')
    print('# EE distance squared Hessian (12x12, MATLAB codegen)')
    print('# ─────────────────────────────────────────────────────────────')
    print(generate_ee_hessian(ee_text))
    print('')
    print('# ─────────────────────────────────────────────────────────────')
    print('# PT distance squared Hessian (12x12, MATLAB codegen)')
    print('# ─────────────────────────────────────────────────────────────')
    print(generate_pt_hessian(pt_text))


if __name__ == '__main__':
    main()
