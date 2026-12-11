"""joint_spectrum.clip_psd puts a sinusoid's power at its frequency, with the right total."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "tools"))
from joint_spectrum import FPS, boot_ratio, clip_psd  # noqa: E402


def test_sinusoid_peak_and_power():
    t = np.arange(200) / FPS
    f0, amp = 5.0, 0.01                                              # 5 Hz, 1 cm, on x of every joint
    c = np.zeros((200, 21, 3))
    c[:, :, 0] = amp * np.sin(2 * np.pi * f0 * t)[:, None]
    psd = clip_psd(c, 32)
    freqs = np.fft.rfftfreq(32, 1 / FPS)
    assert freqs[np.argmax(psd)] == f0
    power = psd.sum() * (freqs[1] - freqs[0])
    assert abs(power - amp ** 2 / 2) < 0.05 * amp ** 2 / 2           # variance of the sinusoid


def test_short_clip_is_padded():
    assert clip_psd(np.random.default_rng(0).normal(size=(20, 21, 3)), 32).shape == (17,)


def test_boot_ratio_of_identical_sets_is_one():
    a = np.random.default_rng(1).uniform(1, 2, size=100)
    r, lo, hi = boot_ratio(a, a)
    assert r == lo == hi == 1.0
