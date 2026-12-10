"""
Simulated observations for Wenuray's examples (the tutorial and the gallery), made with Pyralysis's
simulation framework and its noise injectors, and written as measurement sets CASA reads.

For each observation it writes, next to each other:

- <ms>: the observation, with antenna gain errors then thermal noise (multiplicative before
  additive, as in a receiver chain) in DATA;
- <ms>.ideal: the same observation and the same thermal noise without gain errors, what a perfect
  calibration would give;
- <ms>.gains.npz: each antenna's injected gain relative to the reference antenna, per integration.

It runs with a Python that has Pyralysis (4.0 or later) and imports neither wenuray nor casatools.
"""
from dataclasses import dataclass
from importlib import resources
from typing import List, Optional, Tuple

import astropy.units as u
import numpy as np

BOLTZMANN = 1.380649e-23  # J/K
JANSKY = 1e-26  # W m^-2 Hz^-1
SPEED_OF_LIGHT = 299792458.0
APERTURE_EFFICIENCY = 0.7  # ThermalNoiseInjector's default
# A fixed date: by default an hour angle refers to the current time, so every run would observe at
# other times
REFERENCE_TIME = "2026-06-21T00:00:00"


@dataclass(frozen=True)
class Observation:
    """
    One simulated observation

    Parameters
    ----------
    configuration :
        A Pyralysis antenna configuration, e.g. "vla.a.cfg" or "alma.cycle10.6.cfg"
    frequency, bandwidth :
        The centre frequency and the width of its single channel, in Hz
    system_temperature :
        In K, for the radiometer equation
    phase_error, amplitude_error :
        The antenna gain errors' rms: degrees of phase and fractional amplitude
    declination :
        Of the target, e.g. "-37d09m16s"; the right ascension is fixed
    seed :
        Of the gain errors (the thermal noise uses seed + 1)
    integration, duration :
        In seconds
    coherence_time :
        In seconds, the lag at which the gain errors' correlation drops to 1/e: they drift
        smoothly over it. None draws them anew for every integration
    """
    configuration: str
    frequency: float
    bandwidth: float
    system_temperature: float
    phase_error: float
    amplitude_error: float
    declination: str
    seed: int
    integration: float = 30.0
    duration: float = 7200.0
    coherence_time: Optional[float] = None

    @property
    def path(self) -> str:
        return str(resources.files("pyralysis.simulation") / "antenna_configs" / self.configuration)

    def antennas(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        The antennas' positions (m), dish diameters (m) and names, from the configuration file
        """
        rows = [
            line.split() for line in open(self.path)
            if line.strip() and not line.lstrip().startswith("#")
        ]
        positions = np.array([[float(value) for value in row[:3]] for row in rows])
        return positions, np.array([float(row[3]) for row in rows]), [row[4] for row in rows]

    def baselines(self) -> np.ndarray:
        positions, _, _ = self.antennas()
        first, second = np.triu_indices(len(positions), 1)
        return np.linalg.norm(positions[first] - positions[second], axis=1)

    @property
    def longest_baseline(self) -> float:
        return float(self.baselines().max())

    @property
    def shortest_baseline(self) -> float:
        return float(self.baselines().min())

    @property
    def resolution(self) -> float:
        """
        lambda / the longest baseline, in arcsec: about the synthesized beam's width
        """
        return float(np.degrees(SPEED_OF_LIGHT / self.frequency / self.longest_baseline) * 3600)

    @property
    def largest_scale(self) -> float:
        """
        About the largest angular scale the array images, 0.6 lambda / the shortest baseline, in
        arcsec: emission much larger is resolved out
        """
        return float(
            np.degrees(0.6 * SPEED_OF_LIGHT / self.frequency / self.shortest_baseline) * 3600
        )

    @property
    def reference_antenna(self) -> str:
        """
        The antenna nearest the array's centre: it sees every other on short baselines
        """
        positions, _, names = self.antennas()
        return names[int(np.argmin(np.linalg.norm(positions - positions.mean(axis=0), axis=1)))]

    @property
    def image_noise(self) -> float:
        """
        The thermal noise of a naturally weighted Stokes I image, in Jy/beam, from the radiometer
        equation: SEFD / sqrt(npol N (N - 1) bandwidth duration)
        """
        _, diameters, _ = self.antennas()
        area = APERTURE_EFFICIENCY * np.pi * (np.median(diameters) / 2)**2
        sefd = 2 * BOLTZMANN * self.system_temperature / area / JANSKY
        nantennas = len(diameters)
        return float(
            sefd / np.sqrt(2 * nantennas * (nantennas - 1) * self.bandwidth * self.duration)
        )


def disk_with_core(
    radius: float, inner_radius: float, ring_flux: float, core_flux: float, companion_flux: float,
    companion_offset: float, centre
) -> list:
    """
    The sky: a ring with a gap (radii in arcsec), inclined by 30 degrees, a compact core at its
    centre, and a faint compact companion companion_offset arcsec away
    """
    from astropy.coordinates import Angle
    from pyralysis.models.sky.disk_source import DiskSource
    from pyralysis.models.sky.point_source import PointSource

    ring = DiskSource(
        reference_intensity=ring_flux,
        sky_position=centre,
        profile_type="ring",  # inner_radius applies to "ring" (and "power_law") only
        major_radius=Angle(radius * u.arcsec),
        inner_radius=Angle(inner_radius * u.arcsec),
        inclination=Angle(30 * u.deg),
        position_angle=Angle(60 * u.deg),
    )
    sources = [ring, PointSource(reference_intensity=core_flux, sky_position=centre)]
    if companion_flux:
        companion = centre.spherical_offsets_by(
            companion_offset * 0.6 * u.arcsec, companion_offset * 0.8 * u.arcsec
        )
        sources.append(PointSource(reference_intensity=companion_flux, sky_position=companion))
    return sources


def target(observation: Observation):
    from astropy.coordinates import SkyCoord

    return SkyCoord("15h15m48.4s", observation.declination)


def observe(observation: Observation, sources: list):
    """
    The noiseless observation: Pyralysis's simulation pipeline, from an hour before transit for
    the observation's duration
    """
    from astropy.time import Time
    from pyralysis.pipelines.simulation import SimulationContext, SimulationPipeline

    context = SimulationContext(
        config={
            "antenna_config_path": observation.path,
            "sources": sources,
            "observation_config": {
                "center_frequency": observation.frequency * u.Hz,
                "channel_width": observation.bandwidth * u.Hz,
                "n_channels": 1,
                "pointing_position": target(observation),
                "hour_angle": "-{0:g}h".format(observation.duration / 7200),
                "integration_time": observation.integration * u.s,
                "observation_time": "{0:g}s".format(observation.duration),
                "reference_time": Time(REFERENCE_TIME, scale="utc"),
            },
        }
    )
    SimulationPipeline().run(context)
    return context.dataset


def gain_errors(observation: Observation):
    """
    Antenna-based gains, from Pyralysis's AntennaGainModel: each antenna's phase and the logarithm
    of its amplitude. With a coherence time T they drift smoothly, as the atmosphere's do: a
    stationary Gaussian process with the squared-exponential correlation exp[-(tau / T)^2]
    (PowerLawProcess with hurst 1). Without, they are drawn anew for every integration, so only
    solutions at every integration can follow them. The logarithm's rms s makes the amplitude's
    fractional rms sqrt(exp(s^2) - 1) amplitude_error
    """
    from pyralysis.injectors import AntennaGainInjector
    from pyralysis.models.noise import AntennaGainModel, PowerLawProcess, WhiteProcess

    rms = (
        np.radians(observation.phase_error),
        float(np.sqrt(np.log1p(observation.amplitude_error**2))),
    )
    if observation.coherence_time is None:
        phase, log_amplitude = (WhiteProcess(value) for value in rms)
    else:
        phase, log_amplitude = (
            PowerLawProcess(value, coherence_time=observation.coherence_time, hurst=1.0)
            for value in rms
        )
    model = AntennaGainModel(phase=(phase, ), log_amplitude=(log_amplitude, ))
    return AntennaGainInjector(model=model, seed=observation.seed)


def thermal_noise(observation: Observation):
    """
    Radiometer-equation noise; Pyralysis also writes SIGMA and WEIGHT for it
    """
    from pyralysis.injectors import ThermalNoiseInjector

    return ThermalNoiseInjector(
        system_temperature=observation.system_temperature,
        integration_time=observation.integration,
        channel_bandwidth=observation.bandwidth,
        aperture_efficiency=APERTURE_EFFICIENCY,
        seed=observation.seed + 1,
    )


def write(dataset, path: str) -> None:
    """
    Writes the dataset as a measurement set CASA reads: with every subtable, and a FEED table
    filled for the antennas' feeds
    """
    from pyralysis.io import DaskMS

    DaskMS(output_name=path).write(dataset, tables="ALL")


def write_ideal(dataset, path: str) -> None:
    """
    <ms>.ideal: a copy of the observation whose DATA are the dataset's. The writer may store rows
    in another order than the dataset holds them, so rows are matched by time and baseline, which
    one field and one spectral window make unique
    """
    import shutil

    from casacore.tables import table

    (ms, ) = dataset.ms_list
    visibilities = ms.visibilities.dataset
    keys = [visibilities[column].data.compute() for column in ("TIME", "ANTENNA1", "ANTENNA2")]
    data = visibilities["DATA"].data.compute()
    shutil.copytree(path, path + ".ideal")
    with table(path + ".ideal", readonly=False, ack=False) as ideal:
        written = [ideal.getcol(column) for column in ("TIME", "ANTENNA1", "ANTENNA2")]
        # The dataset's rows in key order, then placed where each key sits in the measurement set
        order = np.lexsort(keys[::-1])
        place = np.lexsort(written[::-1])
        if not all(np.array_equal(key[order], column[place]) for key, column in zip(keys, written)):
            raise RuntimeError("The ideal observation doesn't hold the observation's rows")
        rows = np.empty_like(order)
        rows[place] = order
        ideal.putcol("DATA", data[rows])


def write_injected_gains(observation: Observation, gains, path: str) -> None:
    """
    <ms>.gains.npz: each antenna's injected gain relative to the reference antenna,
    g_i conj(g_ref), per integration, from the gain table Pyralysis drew (one spectral window, one
    channel)
    """
    from casacore.tables import table

    with table(path + "/ANTENNA", ack=False) as antennas:
        names = list(antennas.getcol("NAME"))
    reference = names.index(observation.reference_antenna)
    table_gains = gains.compute_complex_gains(0)[:, :, 0]
    relative = table_gains * np.conj(table_gains[reference])
    np.savez(
        path + ".gains.npz", times=gains.times, gains=relative, names=names, reference=reference
    )


def simulate(observation: Observation, sources: list, path: str) -> None:
    """
    Writes the observation, its ideal copy and its injected gains. The gains are drawn once and
    kept; the thermal noise, seeded, is the same in both observations
    """
    corrupted = observe(observation, sources)
    injector = gain_errors(observation)
    gains = injector.generate_gains(corrupted)
    # Multiplicative before additive, as in a receiver chain
    corrupted = injector.apply_gains(corrupted, gains)
    corrupted = thermal_noise(observation).apply(corrupted)
    write(corrupted, path)
    ideal = observe(observation, sources)
    thermal_noise(observation).apply(ideal)
    write_ideal(ideal, path)
    write_injected_gains(observation, gains, path)
