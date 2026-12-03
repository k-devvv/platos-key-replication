from typing import Dict
import numpy as np


def fit_platos_key_map(z_a: np.ndarray, z_b: np.ndarray) -> Dict[str, object]:
    """Closed-form Procrustes / semi-orthogonal map + global Frobenius scale."""
    za = z_a.astype(np.float64)
    zb = z_b.astype(np.float64)

    mu_a = za.mean(axis=0)
    mu_b = zb.mean(axis=0)
    za_c = za - mu_a
    zb_c = zb - mu_b

    cross_cov = zb_c.T @ za_c  # (d_B, d_A)
    u, _, vt = np.linalg.svd(cross_cov, full_matrices=False)
    r_mat = u @ vt

    norm_a = np.linalg.norm(za_c, ord="fro")
    norm_b = np.linalg.norm(zb_c, ord="fro")
    scale = float(norm_b / (norm_a + 1e-12))

    d_min = min(r_mat.shape)
    if r_mat.shape[0] >= r_mat.shape[1]:
        orth_err = float(np.linalg.norm(r_mat.T @ r_mat - np.eye(d_min), ord="fro"))
    else:
        orth_err = float(np.linalg.norm(r_mat @ r_mat.T - np.eye(d_min), ord="fro"))

    return {
        "mu_a": mu_a.astype(np.float32),
        "mu_b": mu_b.astype(np.float32),
        "R": r_mat.astype(np.float32),
        "scale": scale,
        "orth_err": orth_err,
    }


def apply_platos_key_map(z_a: np.ndarray, mapping: Dict[str, object]) -> np.ndarray:
    mu_a = mapping["mu_a"]
    mu_b = mapping["mu_b"]
    r_mat = mapping["R"]
    s = float(mapping["scale"])
    return (mu_b + s * ((z_a.astype(np.float32) - mu_a) @ r_mat.T)).astype(np.float32)


def fit_random_orthogonal_control(z_a: np.ndarray, z_b: np.ndarray, seed: int = 123) -> Dict[str, object]:
    base = fit_platos_key_map(z_a, z_b)
    d_b, d_a = base["R"].shape
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((max(d_b, d_a), min(d_b, d_a)))
    q, _ = np.linalg.qr(g, mode="reduced")
    if d_b < d_a:
        q = q.T
    return {
        "mu_a": base["mu_a"],
        "mu_b": base["mu_b"],
        "R": q.astype(np.float32),
        "scale": base["scale"],
    }


def fit_shuffled_pairing_control(z_a: np.ndarray, z_b: np.ndarray, seed: int = 999) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(z_a.shape[0])
    return fit_platos_key_map(z_a[perm], z_b)
