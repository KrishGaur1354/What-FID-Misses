"""foot_contact_terms must decompose the panel's two sliding measures exactly (added 2026-12-07)."""
import numpy as np

from haarq.biomech import (CONTACT_JOINTS, biomech_report, foot_contact_terms, foot_sliding,
                           foot_sliding_height)


def _clip(T=60, seed=0, lift=0.0):
    rng = np.random.default_rng(seed)
    j = np.cumsum(rng.normal(0, 0.01, (T, 22, 3)), axis=0)
    j[..., 1] = np.abs(j[..., 1]) + lift
    return j


def test_decomposes_both_sliding_measures():
    j = _clip()
    c = (np.random.default_rng(1).random((59, 4)) > 0.4).astype(float)
    t = foot_contact_terms(j, contacts=c)
    T, fps = j.shape[0], 20
    assert np.isclose(t["fs_contact_disp"] / T * fps, foot_sliding(j, fps=fps, contacts=c))
    assert np.isclose(t["fsh_contact_disp"] / T * fps, foot_sliding_height(j, fps=fps))
    assert t["fs_contact_steps"] == c.sum()
    assert t["fs_all_steps"] == (T - 1) * len(CONTACT_JOINTS)


def test_no_contact_is_counted_not_nan():
    j = _clip(lift=1.0)                                     # every joint 1 m above the floor
    t = foot_contact_terms(j, contacts=np.zeros((59, 4)))
    assert t["fs_no_contact"] == 1.0 and t["fsh_no_contact"] == 1.0
    assert t["fs_contact_disp"] == 0.0 and t["fsh_contact_steps"] == 0.0
    assert all(np.isfinite(v) for v in t.values())


def test_report_carries_the_terms():
    r = biomech_report(_clip())
    for k in ("fs_contact_disp", "fs_contact_steps", "fs_no_contact", "fsh_contact_disp",
              "fsh_contact_steps", "fsh_no_contact", "fs_all_steps"):
        assert k in r
