"""
Scene serialization: save and load warp_ipc Scene to/from JSON.

Serializes the scene construction parameters (not computed data like Dm_inv),
so that loading replays the scene construction calls.

Reference: libuipc SceneIO (save/load via scene.json)
"""

import json
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


def _np_to_list(arr):
    """Convert numpy array to nested list for JSON serialization."""
    if arr is None:
        return None
    return np.asarray(arr).tolist()


def _list_to_np(lst, dtype=np.float64):
    """Convert list back to numpy array."""
    if lst is None:
        return None
    return np.array(lst, dtype=dtype)


class SceneIO:
    """Save and load warp_ipc Scene to/from JSON."""

    @staticmethod
    def save(scene, path: str):
        """Save a Scene to JSON file.

        Serializes the scene's construction parameters so that
        loading can replay the scene construction.

        Args:
            scene: warp_ipc Scene object (before build())
            path: output JSON file path
        """
        data = {
            'version': 1,
            'config': {
                'dt': scene._dt,
                'gravity': scene._gravity.tolist(),
                'd_hat': scene._d_hat,
                'kappa': scene._kappa,
                'mu_friction': scene._mu_friction,
                'eps_velocity': scene._eps_velocity,
                'mesh_contact': scene._mesh_contact,
                'constitution': scene._constitution,
                'abd_kappa_affine': scene._abd_kappa_affine,
            },
            'contact_tabular': {
                'elements': scene._contact_elements,
                'pairs': [list(p) for p in scene._contact_pairs],
            },
            'meshes': [],
            'shell_meshes': [],
            'abd_bodies': [],
            'half_planes': [],
            'springs': [],
        }

        # Serialize FEM meshes
        for m in scene._meshes:
            data['meshes'].append({
                'positions': _np_to_list(m['positions']),
                'velocities': _np_to_list(m['velocities']),
                'masses': _np_to_list(m['masses']),
                'tet_indices': _np_to_list(m['tet_indices']),
                'Dm_inv': _np_to_list(m['Dm_inv']),
                'volumes': _np_to_list(m['volumes']),
                'tet_mu': _np_to_list(m['tet_mu']),
                'tet_lambda': _np_to_list(m['tet_lambda']),
                'surf_tris': _np_to_list(m['surf_tris']),
                'surf_edges': _np_to_list(m['surf_edges']),
                'mu_friction': m.get('mu_friction'),
                'contact_element': m.get('contact_element'),
                'is_kinematic': m.get('is_kinematic', False),
            })

        # Serialize shell meshes
        for sm in scene._shell_meshes:
            data['shell_meshes'].append({
                'positions': _np_to_list(sm['positions']),
                'velocities': _np_to_list(sm['velocities']),
                'masses': _np_to_list(sm['masses']),
                'triangles': _np_to_list(sm['triangles']),
                'IB': _np_to_list(sm['IB']),
                'rest_area': _np_to_list(sm['rest_area']),
                'thickness': sm['thickness'],
                'stretchS': sm['stretchS'],
                'shearS': sm['shearS'],
                'surf_tris': _np_to_list(sm['surf_tris']),
                'surf_edges': _np_to_list(sm['surf_edges']),
                'hinge_indices': _np_to_list(sm['hinge_indices']),
                'hinge_rest_lengths': _np_to_list(sm['hinge_rest_lengths']),
                'hinge_h_bars': _np_to_list(sm['hinge_h_bars']),
                'hinge_theta_bars': _np_to_list(sm['hinge_theta_bars']),
                'hinge_V_bars': _np_to_list(sm['hinge_V_bars']),
                'hinge_kappas': _np_to_list(sm['hinge_kappas']),
                'mu_friction': sm.get('mu_friction'),
            })

        # Serialize ABD bodies
        for body in scene._abd_bodies:
            data['abd_bodies'].append({
                'rest_positions': _np_to_list(body['rest_positions']),
                'world_positions': _np_to_list(body['world_positions']),
                'proxy_a1': _np_to_list(body['proxy_a1']),
                'proxy_a2': _np_to_list(body['proxy_a2']),
                'proxy_a3': _np_to_list(body['proxy_a3']),
                'proxy_p': _np_to_list(body['proxy_p']),
                'masses': _np_to_list(body['masses']),
                'volume': body['volume'],
                'surf_tris': _np_to_list(body['surf_tris']),
                'surf_edges': _np_to_list(body['surf_edges']),
                'density': body['density'],
                'is_fixed': body['is_fixed'],
                'velocity': _np_to_list(body.get('velocity')),
                'kappa_affine': body.get('kappa_affine'),
                'mu_friction': body.get('mu_friction'),
                'contact_element': body.get('contact_element'),
            })

        # Serialize half-planes
        for hp in scene._half_planes:
            origin, normal = hp[0], hp[1]
            ce = hp[2] if len(hp) > 2 else 0
            data['half_planes'].append({
                'origin': _np_to_list(origin),
                'normal': _np_to_list(normal),
                'contact_element': ce,
            })

        # Serialize springs
        for sp in scene._springs:
            data['springs'].append({
                'edges': _np_to_list(sp['edges']),
                'kappa': sp['kappa'],
                'thickness': sp['thickness'],
            })

        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info("Scene saved to %s", path)

    @staticmethod
    def load(path: str):
        """Load a Scene from JSON file.

        Reconstructs the Scene's internal state from serialized data.

        Args:
            path: JSON file path

        Returns:
            Scene object (ready for build())
        """
        from ..engine.scene import Scene

        with open(path, 'r') as f:
            data = json.load(f)

        cfg = data['config']
        scene = Scene()
        scene.set_dt(cfg['dt'])
        scene.set_gravity(np.array(cfg['gravity']))
        scene.set_contact_params(
            d_hat=cfg['d_hat'],
            kappa=cfg['kappa'],
            mu_friction=cfg['mu_friction'],
            eps_velocity=cfg.get('eps_velocity', 1e-3),
            mesh_contact=cfg.get('mesh_contact', False),
        )
        scene._constitution = cfg.get('constitution', 'snh')
        scene.set_abd_kappa_affine(cfg.get('abd_kappa_affine', 1e3))

        # Restore contact tabular
        ct = data.get('contact_tabular', {})
        scene._contact_elements = ct.get('elements', [{'name': 'default'}])
        scene._contact_pairs = [tuple(p) for p in ct.get('pairs', [])]

        # Restore FEM meshes (directly into internal list — already computed)
        for m in data.get('meshes', []):
            scene._meshes.append({
                'positions': _list_to_np(m['positions'], np.float64),
                'velocities': _list_to_np(m['velocities'], np.float64),
                'masses': _list_to_np(m['masses'], np.float64),
                'tet_indices': _list_to_np(m['tet_indices'], np.int32),
                'Dm_inv': np.array(m['Dm_inv'], dtype=np.float64).reshape(-1, 3, 3) if m['Dm_inv'] else np.zeros((0, 3, 3), dtype=np.float64),
                'volumes': _list_to_np(m['volumes'], np.float64),
                'tet_mu': _list_to_np(m['tet_mu'], np.float64),
                'tet_lambda': _list_to_np(m['tet_lambda'], np.float64),
                'surf_tris': _list_to_np(m['surf_tris'], np.int32),
                'surf_edges': _list_to_np(m['surf_edges'], np.int32),
                'mu_friction': m.get('mu_friction'),
                'contact_element': m.get('contact_element'),
                'is_kinematic': m.get('is_kinematic', False),
            })

        # Restore shell meshes
        for sm in data.get('shell_meshes', []):
            scene._shell_meshes.append({
                'positions': _list_to_np(sm['positions'], np.float64),
                'velocities': _list_to_np(sm['velocities'], np.float64),
                'masses': _list_to_np(sm['masses'], np.float64),
                'triangles': _list_to_np(sm['triangles'], np.int32),
                'IB': _list_to_np(sm['IB'], np.float64),
                'rest_area': _list_to_np(sm['rest_area'], np.float64),
                'thickness': sm['thickness'],
                'stretchS': sm['stretchS'],
                'shearS': sm['shearS'],
                'surf_tris': _list_to_np(sm['surf_tris'], np.int32),
                'surf_edges': _list_to_np(sm['surf_edges'], np.int32),
                'hinge_indices': _list_to_np(sm['hinge_indices'], np.int32),
                'hinge_rest_lengths': _list_to_np(sm['hinge_rest_lengths'], np.float64),
                'hinge_h_bars': _list_to_np(sm['hinge_h_bars'], np.float64),
                'hinge_theta_bars': _list_to_np(sm['hinge_theta_bars'], np.float64),
                'hinge_V_bars': _list_to_np(sm['hinge_V_bars'], np.float64),
                'hinge_kappas': _list_to_np(sm['hinge_kappas'], np.float64),
                'mu_friction': sm.get('mu_friction'),
            })

        # Restore ABD bodies
        for body in data.get('abd_bodies', []):
            vel = _list_to_np(body.get('velocity'), np.float64)
            scene._abd_bodies.append({
                'rest_positions': _list_to_np(body['rest_positions'], np.float64),
                'world_positions': _list_to_np(body['world_positions'], np.float64),
                'proxy_a1': _list_to_np(body['proxy_a1'], np.float64),
                'proxy_a2': _list_to_np(body['proxy_a2'], np.float64),
                'proxy_a3': _list_to_np(body['proxy_a3'], np.float64),
                'proxy_p': _list_to_np(body['proxy_p'], np.float64),
                'masses': _list_to_np(body['masses'], np.float64),
                'volume': body['volume'],
                'surf_tris': _list_to_np(body['surf_tris'], np.int32),
                'surf_edges': _list_to_np(body['surf_edges'], np.int32),
                'density': body['density'],
                'is_fixed': body['is_fixed'],
                'velocity': vel,
                'kappa_affine': body.get('kappa_affine'),
                'mu_friction': body.get('mu_friction'),
                'contact_element': body.get('contact_element'),
            })

        # Restore half-planes
        for hp in data.get('half_planes', []):
            origin = np.array(hp['origin'], dtype=np.float64)
            normal = np.array(hp['normal'], dtype=np.float64)
            ce = hp.get('contact_element', 0)
            scene._half_planes.append((origin, normal, ce))

        # Restore springs
        for sp in data.get('springs', []):
            scene._springs.append({
                'edges': _list_to_np(sp['edges'], np.int32),
                'kappa': sp['kappa'],
                'thickness': sp['thickness'],
            })

        logger.info("Scene loaded from %s", path)
        logger.info("  %d FEM meshes, %d shell meshes, %d ABD bodies, %d half-planes, %d springs",
                    len(scene._meshes), len(scene._shell_meshes),
                    len(scene._abd_bodies), len(scene._half_planes), len(scene._springs))
        return scene
