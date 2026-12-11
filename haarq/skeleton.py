"""HumanML3D 22-joint skeleton: kinematic chains and *derived* perceptual weights.

The key, reviewer-friendly idea: we do not hand-tune which joints matter. The
perceptual importance of a joint is read directly off the skeleton topology.
An error at joint j propagates, through forward kinematics, to every joint in
j's kinematic subtree. So a joint's importance is the size of its subtree:
the pelvis (root, 22 descendants) dominates; a wrist (a leaf) is local.

This gives a principled importance map w_j in (0, 1] that the hierarchy-aware
quantizer uses to allocate bits.
"""
import numpy as np

# HumanML3D / T2M 22-joint kinematic chains (Guo et al., HumanML3D, CVPR 2022).
KINEMATIC_CHAINS = [
    [0, 2, 5, 8, 11],       # right leg:  pelvis-rhip-rknee-rankle-rfoot
    [0, 1, 4, 7, 10],       # left leg:   pelvis-lhip-lknee-lankle-lfoot
    [0, 3, 6, 9, 12, 15],   # spine:      pelvis-...-neck-head
    [9, 14, 17, 19, 21],    # right arm:  chest-rcollar-rshoulder-relbow-rwrist
    [9, 13, 16, 18, 20],    # left arm:   chest-lcollar-lshoulder-lelbow-lwrist
]

NUM_JOINTS = 22

JOINT_NAMES = [
    "pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2",
    "l_ankle", "r_ankle", "spine3", "l_foot", "r_foot", "neck", "l_collar",
    "r_collar", "head", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist",
]


def build_parents():
    """Parent index per joint (root's parent is -1)."""
    parents = np.full(NUM_JOINTS, -1, dtype=int)
    for chain in KINEMATIC_CHAINS:
        for a, b in zip(chain[:-1], chain[1:]):
            parents[b] = a
    return parents


def subtree_sizes():
    """Number of joints in each joint's kinematic subtree (inclusive of self)."""
    parents = build_parents()
    children = {j: [] for j in range(NUM_JOINTS)}
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)

    size = np.zeros(NUM_JOINTS, dtype=int)

    def dfs(j):
        s = 1
        for c in children[j]:
            s += dfs(c)
        size[j] = s
        return s

    dfs(0)  # the tree is rooted at the pelvis (joint 0)
    return size


def perceptual_weights():
    """Per-joint importance in (0, 1], normalised so the root weighs 1.0.

    w_j = |subtree(j)| / |subtree(root)|.  Pelvis -> 1.0, a wrist -> ~0.045.
    """
    s = subtree_sizes().astype(float)
    return s / s.max()


def tier_label(weight):
    """Coarse 3-tier label for human-readable reports."""
    if weight >= 0.5:
        return "core"        # root + lower spine
    if weight >= 0.12:
        return "proximal"    # hips, chest, shoulders, knees
    return "distal"          # ankles, feet, wrists, head tip
