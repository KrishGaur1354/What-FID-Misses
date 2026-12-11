import pytest

from jetson.tegra import parse_line, parse_log, summarise

LINE = ("10-08-2026 14:02:15 RAM 3012/7620MB (lfb 2x4MB) SWAP 0/3810MB (cached 0MB) "
        "CPU [2%@1510,0%@1510,off,off,10%@729,0%@729] GR3D_FREQ 37% cpu@45.5C soc2@44C tj@46.2C "
        "VDD_IN {p}mW/4980mW VDD_CPU_GPU_CV 480mW/470mW VDD_SOC 1440mW/1430mW")


def test_parse_line():
    s = parse_line(LINE.format(p=5120))
    assert s["ram_mb"] == 3012 and s["gr3d"] == 37 and s["cpu"] == 3.0
    assert s["rails"] == {"VDD_IN": 5120.0, "VDD_CPU_GPU_CV": 480.0, "VDD_SOC": 1440.0}
    assert s["temps"]["tj"] == 46.2
    assert parse_line("tegrastats: starting") is None


def test_energy_is_mean_power_times_duration():
    log = "\n".join(LINE.format(p=p) for p in [4000, 4000, 8000, 8000, 8000, 4000])
    samples = parse_log(log + "\nnot a sample\n")
    assert len(samples) == 6
    r = summarise(samples, 0.1, start_s=0.2, end_s=0.4, idle_mw=4000)
    assert r["samples"] == 3 and r["mean_mw"] == 8000
    assert r["energy_j"] == pytest.approx(8.0 * 0.2)
    assert r["energy_above_idle_j"] == pytest.approx(4.0 * 0.2)
    with pytest.raises(ValueError):
        summarise(samples, 0.1, start_s=5, end_s=6)
