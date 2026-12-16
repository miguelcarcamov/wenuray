"""
Spectral windows with different numbers of channels, as ALMA's continuum windows next to narrow
line windows (60 and 3 channels in a Band 1 observation): the rows of the measurement set then have
no single shape, and the sample must read each data description on its own.
"""
import numpy as np
import pytest
from casatools import measures, simulator, table

from wenuray.config import Selection
from wenuray.selfcalibration.preflight import read_sample
from wenuray.testing import DIRECTION, NANTENNAS

CHANNELS = {"wide": 4, "narrow": 1}


def simulate_mixed_channels_ms(path: str) -> str:
    """
    Eight antennas, a 4-channel and a 1-channel window in alternate scans, an hour of 60 s
    integrations of noise
    """
    rng = np.random.default_rng(7)
    east, north = rng.uniform(-2000, 2000, NANTENNAS), rng.uniform(-2000, 2000, NANTENNAS)
    me, sm = measures(), simulator()
    sm.open(path)
    sm.setconfig(
        telescopename="VLA",
        x=east.tolist(),
        y=north.tolist(),
        z=[0.0] * NANTENNAS,
        dishdiameter=[25.0] * NANTENNAS,
        mount=["alt-az"] * NANTENNAS,
        antname=["A{0}".format(i) for i in range(NANTENNAS)],
        padname=["P{0}".format(i) for i in range(NANTENNAS)],
        coordsystem="local",
        referencelocation=me.observatory("VLA")
    )
    for index, (name, nchan) in enumerate(CHANNELS.items()):
        sm.setspwindow(
            spwname=name,
            freq="{0}GHz".format(5 + index),
            deltafreq="32MHz",
            freqresolution="32MHz",
            nchannels=nchan,
            stokes="RR LL"
        )
    sm.setfeed(mode="perfect R L")
    sm.setfield(sourcename="target", sourcedirection=me.direction(*DIRECTION))
    sm.setlimits(shadowlimit=0.001, elevationlimit="8deg")
    sm.setauto(autocorrwt=0.0)
    sm.settimes(
        integrationtime="60s",
        usehourangle=True,
        referencetime=me.epoch("utc", "2024/01/01/00:00:00")
    )
    # The windows alternate every two integrations, so that any block of rows holds both, as in
    # data whose windows are observed together
    for start in range(-30, 30, 2):
        name = list(CHANNELS)[(start // 2) % 2]
        sm.observe(
            sourcename="target",
            spwname=name,
            starttime="{0}min".format(start),
            stoptime="{0}min".format(start + 2)
        )
    sm.setnoise(mode="simplenoise", simplenoise="0.1Jy")
    sm.corrupt()
    sm.close()
    me.done()
    return path


def exact_weights(ms: str) -> tuple:
    """The sum of the weights and of their squares over every unflagged channel and parallel hand"""
    tool = table()
    total, squares = 0.0, 0.0
    tool.open(ms)
    try:
        for ddid in np.unique(tool.getcol("DATA_DESC_ID")):
            rows = tool.query("DATA_DESC_ID == {0} AND ANTENNA1 != ANTENNA2".format(int(ddid)))
            try:
                flags = rows.getcol("FLAG")
                hands = sorted({0, flags.shape[0] - 1})
                weights = rows.getcol("WEIGHT")[hands]
                unflagged = (~flags[hands]).sum(axis=1)
                total += float(np.sum(weights * unflagged))
                squares += float(np.sum(weights**2 * unflagged))
            finally:
                rows.close()
    finally:
        tool.close()
        tool.done()
    return total, squares


@pytest.fixture(scope="module")
def mixed_ms(tmp_path_factory):
    return simulate_mixed_channels_ms(str(tmp_path_factory.mktemp("mixed") / "mixed.ms"))


def test_the_sample_reads_windows_of_different_channel_counts(mixed_ms):
    sample = read_sample(mixed_ms, Selection(), model=False)

    assert sample is not None
    assert sample.channels == tuple(CHANNELS.values())
    assert sample.nantennas == NANTENNAS
    # Both windows hold noise only: the noise is measured on both, by baseline and window
    assert {spw for *_, spw, _ in sample.noise_over_sigma} == {0, 1}


def test_the_weights_are_scaled_by_each_windows_rows(mixed_ms):
    sample = read_sample(mixed_ms, Selection(), model=False)

    assert sample.weights == pytest.approx(exact_weights(mixed_ms), rel=1e-6)
