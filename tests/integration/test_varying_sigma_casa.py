"""
#212: SIGMA that varies within a baseline, as after baseline-dependent averaging, where one
baseline's rows average different numbers of integrations. Here every other integration is four
times noisier and its SIGMA and WEIGHT say so: the weights are right, so the weights check must
read 1, and the thermal noise must be that of the naturally weighted image, not of the noisy rows.
"""
import numpy as np
import pytest
from casatools import table

from wenuray.config import ImageGeometry, Selection
from wenuray.imaging.backends import Tclean
from wenuray.imaging.contract import ImagingRequest
from wenuray.selfcalibration.preflight import read_sample, weight_anomalies
from wenuray.testing import simulate_point_source_ms

IMAGER = Tclean(ImageGeometry(imsize=128, cell="1arcsec"), niter=200, nsigma=3.0)
QUIET, NOISY = 0.05, 0.2


def give_every_other_integration_more_noise(ms: str, seed: int = 5) -> None:
    """Noise of QUIET or NOISY per part, alternating by integration, with SIGMA and WEIGHT to match"""
    tool = table()
    tool.open(ms, nomodify=False)
    try:
        times = tool.getcol("TIME")
        integration = np.unique(times, return_inverse=True)[1]
        sigma = np.where(integration % 2 == 0, QUIET, NOISY)
        data = tool.getcol("DATA")
        rng = np.random.default_rng(seed)
        noise = sigma[
            None,
            None, :] * (rng.standard_normal(data.shape) + 1j * rng.standard_normal(data.shape))
        for column in ("DATA", "CORRECTED_DATA"):
            tool.putcol(column, data + noise)
        tool.putcol("SIGMA", np.broadcast_to(sigma, tool.getcol("SIGMA").shape).copy())
        tool.putcol("WEIGHT", np.broadcast_to(1 / sigma**2, tool.getcol("WEIGHT").shape).copy())
    finally:
        tool.close()
        tool.done()


@pytest.fixture(scope="module")
def varying(tmp_path_factory):
    directory = tmp_path_factory.mktemp("varying")
    ms = simulate_point_source_ms(str(directory / "target.ms"), phase_errors_in=(), noise=0.0)
    give_every_other_integration_more_noise(ms)
    result = IMAGER.image(ImagingRequest(ms, str(directory / "model"), Selection()))
    return read_sample(ms, Selection()), result


def test_right_weights_read_right(varying):
    sample, _ = varying
    ratios = [ratio for *_, ratio in sample.noise_over_sigma]

    assert np.median(ratios) == pytest.approx(1.0, rel=0.05)
    assert weight_anomalies(sample) == ""


def test_the_thermal_noise_is_the_naturally_weighted_residuals(varying):
    sample, result = varying

    # Before #212 it read about 2.8 times the residual's: the noise of the pooled differences,
    # mostly set by the noisy integrations, scaled by weights mostly set by the quiet ones
    assert result.statistics().rms == pytest.approx(sample.thermal_noise, rel=0.15)
