"""Skeleton descriptions for the physics panel (``haarq.biomech``): HumanML3D and KIT-ML.

The panel's metrics need, per dataset: the kinematic tree (bone lengths), the hinge joints
(knee and elbow angles), the foot joints (floor, sliding, clipping), the four joints whose
contact labels close the feature vector, the frame rate, and the length unit. Thresholds
inside the metrics are in metres, so joints are converted with ``unit_to_m`` first.

HumanML3D (Guo et al., CVPR 2022): 22 joints, 20 fps, metres, contact labels for
(7 l_ankle, 10 l_foot, 8 r_ankle, 11 r_foot).

KIT-ML, as processed in the HumanML3D repository (``paramUtil.kit_kinematic_chain``;
``motion_representation``: ``fid_l = [14, 15]``, ``fid_r = [19, 20]``): 21 joints, 12.5 fps.
The two leg chains are [0, 11..15] and [0, 16..20], the arms [3, 5, 6, 7] and [3, 8, 9, 10].
The upstream code labels sides inconsistently (``face_joint_indx`` calls 11 the right hip,
``fid_l`` puts 14 and 15 on the left), so sides are not named here; no metric depends on
them. **The length unit of KIT-ML ``new_joints`` was measured, not assumed** (``tools/skeleton_units.py``,
job 389073): 0.00167 m per unit, from the leg length, which carries the foot metrics; single
bones disagree by up to 34% because the two skeletons have different proportions, so the
physics thresholds (5 cm contact height and the like) are approximate on KIT.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class SkeletonSpec:
    name: str
    num_joints: int
    chains: List[List[int]]
    hinges: Dict[str, Tuple[int, int, int]]          # name -> (parent, joint, child)
    hinge_limits: Dict[str, Tuple[float, float]]     # interior angle range, degrees
    feet: Tuple[int, int]                            # lowest foot (toe) joints
    contact_joints: Tuple[int, int, int, int]        # order of the 4 contact-label channels
    root: int = 0
    fps: float = 20.0
    unit_to_m: Optional[float] = 1.0
    feature_dim: int = 263
    notes: str = field(default="", compare=False)

    def parents(self):
        p = [-1] * self.num_joints
        for chain in self.chains:
            for a, b in zip(chain[:-1], chain[1:]):
                p[b] = a
        return p

    def bone_edges(self):
        return [(p, j) for j, p in enumerate(self.parents()) if p >= 0]

    def require_units(self):
        if self.unit_to_m is None:
            raise ValueError(f"{self.name}: length unit not measured yet (set unit_to_m from "
                             "tools/skeleton_units.py on the data server)")
        return self.unit_to_m


_KNEE, _ELBOW = (25.0, 181.0), (20.0, 181.0)

HML3D = SkeletonSpec(
    name="hml3d", num_joints=22,
    chains=[[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]],
    hinges={"l_knee": (1, 4, 7), "r_knee": (2, 5, 8), "l_elbow": (16, 18, 20), "r_elbow": (17, 19, 21)},
    hinge_limits={"l_knee": _KNEE, "r_knee": _KNEE, "l_elbow": _ELBOW, "r_elbow": _ELBOW},
    feet=(10, 11), contact_joints=(7, 10, 8, 11), fps=20.0, unit_to_m=1.0, feature_dim=263)

KIT = SkeletonSpec(
    name="kit", num_joints=21,
    chains=[[0, 11, 12, 13, 14, 15], [0, 16, 17, 18, 19, 20], [0, 1, 2, 3, 4], [3, 5, 6, 7], [3, 8, 9, 10]],
    hinges={"knee_a": (11, 12, 13), "knee_b": (16, 17, 18), "elbow_a": (5, 6, 7), "elbow_b": (8, 9, 10)},
    hinge_limits={"knee_a": _KNEE, "knee_b": _KNEE, "elbow_a": _ELBOW, "elbow_b": _ELBOW},
    feet=(15, 20), contact_joints=(14, 15, 19, 20), fps=12.5, unit_to_m=0.00167, feature_dim=251,
    notes="unit_to_m measured on the data server (job 389073): HumanML3D leg (thigh + shin) 0.821 m against "
          "491 KIT units over 300 train clips each; single bones give 0.00138 to 0.00185")

SPECS = {"hml3d": HML3D, "kit": KIT}
