"""JetNet30 observables, matching main@c526691 generation comparison.

Particles are massless four-vectors with pT=exp(log pT), relative eta/phi.
Tau ratios use beta=1 and exclusive-kT axes with FastJet R=0.8.
No global HDF5 value is used here.
"""

from __future__ import annotations

import numpy as np

NAMES = ("jet_pt", "jet_mass", "jet_width", "jet_ptd",
         "multiplicity", "mass_over_pt", "tau21", "tau32")


def jet_observables(data: np.ndarray, counts: np.ndarray, jet_def) -> np.ndarray:
    import fastjet

    n = len(data)
    mask = np.arange(data.shape[1])[None, :] < counts[:, None]
    active = np.where(mask[:, :, None], data, 0.0)
    finite_particles = np.isfinite(active).all(axis=(1, 2))
    with np.errstate(over="ignore", invalid="ignore"):
        pt = np.where(mask, np.exp(active[:, :, 2]), 0.0)
        eta, phi = active[:, :, 0], active[:, :, 1]
        px, py, pz, energy = (
            pt * np.cos(phi), pt * np.sin(phi),
            pt * np.sinh(eta), pt * np.cosh(eta),
        )
        jpx, jpy, jpz, je = (a.sum(axis=1) for a in (px, py, pz, energy))
        jet_pt = np.hypot(jpx, jpy)
        mass2 = je**2 - jpx**2 - jpy**2 - jpz**2
        jet_mass = np.sqrt(np.maximum(mass2, 0.0))
        jet_eta = np.arcsinh(jpz / jet_pt)
        jet_phi = np.arctan2(jpy, jpx)
        dphi = (phi - jet_phi[:, None] + np.pi) % (2 * np.pi) - np.pi
        dr = np.hypot(eta - jet_eta[:, None], dphi)
        sum_pt = pt.sum(axis=1)
        width = (pt * dr).sum(axis=1) / sum_pt
        ptd = np.sqrt((pt**2).sum(axis=1)) / sum_pt
        mass_over_pt = jet_mass / jet_pt
    valid_core = finite_particles & np.isfinite(jet_pt) & np.isfinite(jet_mass)
    valid_core &= mass2 >= -1e-5
    valid_shape = valid_core & (counts > 0)
    valid_shape &= np.isfinite(np.column_stack((width, ptd, mass_over_pt))).all(axis=1)
    result = np.full((n, len(NAMES)), np.nan, dtype=np.float32)
    result[:, 4] = counts
    result[valid_core, 0] = jet_pt[valid_core]
    result[valid_core, 1] = jet_mass[valid_core]
    result[valid_shape, 2] = width[valid_shape]
    result[valid_shape, 3] = ptd[valid_shape]
    result[valid_shape, 5] = mass_over_pt[valid_shape]

    for i in np.flatnonzero(valid_shape & (counts >= 3)):
        count = int(counts[i])
        particles = [
            fastjet.PseudoJet(float(a), float(b), float(c), float(d))
            for a, b, c, d in zip(
                px[i, :count], py[i, :count], pz[i, :count], energy[i, :count], strict=True
            )
        ]
        sequence = fastjet.ClusterSequence(particles, jet_def)
        taus = []
        for n_axes in (1, 2, 3):
            axes = sequence.exclusive_jets(n_axes)
            axis_eta = np.asarray([axis.eta() for axis in axes])
            axis_phi = np.asarray([axis.phi() for axis in axes])
            delta_phi = (phi[i, :count, None] - axis_phi[None, :] + np.pi) % (2 * np.pi) - np.pi
            distance = np.hypot(eta[i, :count, None] - axis_eta[None, :], delta_phi)
            taus.append(float(np.sum(pt[i, :count] * distance.min(axis=1)) / sum_pt[i]))
        if taus[0] > 0:
            result[i, 6] = taus[1] / taus[0]
        if taus[1] > 0:
            result[i, 7] = taus[2] / taus[1]
    return result


def compact_predictions(data: np.ndarray, selected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack predicted slots only; truth mask/count is deliberately not an argument."""
    packed = np.zeros_like(data)
    counts = selected.sum(axis=1).astype(np.int64)
    for i, count in enumerate(counts):
        packed[i, :count] = data[i, selected[i]]
    return packed, counts
