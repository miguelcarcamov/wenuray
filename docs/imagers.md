# Imagers

Every self-calibration round images the data, and the model of that image becomes the reference
the next `gaincal` solves against. Wenuray doesn't mind which algorithm makes that model, as long
as the imager keeps to one contract.

## The contract

An imager images `CORRECTED_DATA` and writes its model to `MODEL_DATA`. `Imager.image()` enforces
both and raises `ImagerContractError` otherwise.

It also raises `ValueError`, before imaging, when the cell is coarser than the Nyquist cell of the
selected data: the image grid can't hold the longest baselines, so the model written for them would
mislead the next solve. The message gives the largest cell that works, and the
`Selection(uvrange=...)` that leaves those baselines out of the solve, the apply and the image
alike.

**The grid can come from the data.** `ImageGeometry(cell="auto", imsize="auto")` derives the cell
from the Nyquist cell of the selected data, divided by `oversampling` (default 2.5, about 5 pixels
across the beam), and the size from the primary beam: `field_of_view` FWHMs (default 2.5, out to
the main lobe's first null), 1.02 λ/D at the lowest selected frequency with the smallest dish,
rounded up to a size FFTs handle well. Both factors are yours to change, in Python or a recipe
(`geometry = { cell = "auto", imsize = "auto", oversampling = 3 }`). A run derives the grid once,
when it starts, logs it, and records it in `selfcal.toml`'s provenance.

Imagers take two config objects, `ImageGeometry` (`imsize`, `cell`, ...) and `Weighting` (natural
by default), and pass every other option to the backend with the backend's own parameter names.

## tclean

`Tclean(geometry, weighting, **tclean_options)` runs CASA tclean, with tclean's own parameter
names. See the [tclean documentation](https://casadocs.readthedocs.io/en/stable/api/tt/casatasks.imaging.tclean.html)
and the [Automasking Guide](https://casaguides.nrao.edu/index.php/Automasking_Guide).

## Pyralysis

`Pyralysis(geometry, weighting, terms=[...], optimizer=..., **pyralysis_options)` is
optimization-based reconstruction with [Pyralysis](https://gitlab.com/clirai/pyralysis), with its
own names for terms (`"chi_squared"`, `"l1norm:1e-3"`), the optimizer (`"lbfgsb"`, `"fista"`) and
options (`max_iter`, `mask_mode`, ...). Each reconstruction runs in a separate process, since
Pyralysis's casacore and CASA's can't share one.

```{important}
**Give it a mask** (`mask_mode="file"`, `mask_path=...`): a model free in every pixel can absorb
the gain errors self-calibration should solve for.
```

### Gridding

Pyralysis fits χ² on the visibilities, row by row, but predicts each row's model visibility, and
the χ² gradient, from an FFT of the model on a padded grid, read at the row's (u, v) with a
convolution kernel; its residual image is gridded with the same. Its defaults, a Kaiser-Bessel
kernel tuned to a padding of 1.2 and evaluated at each visibility's own offset, are within about
0.02% of the exact transform, as tclean's are. Pyralysis's options (`estimator`, `ckernel`,
`padding_factor`, ...) change them; see
[Pyralysis's documentation](https://pyralysis.readthedocs.io/).

`hermitian_symmetry=True` predicts the visibilities on the Hermitian half of the uv grid, as
Pyralysis 4.0.0 does without rewriting the data; it is off by default, as in Pyralysis.

Inside its mask, a model with a weak regularisation also fits the noise: the residual there falls
below the thermal noise, which flatters the round's peak S/N. A stronger regularisation term, a
tighter mask or fewer iterations keep the noise in the residual. With `mask_mode="file"`, each
round measures its noise outside the mask and its residual inside it, and Wenuray warns when that
falls below 0.9 times the thermal noise
([#167](https://github.com/miguelcarcamov/wenuray/issues/167)). A `mask_mode="auto"` mask is
built inside Pyralysis and written nowhere, so those rounds' noise is measured over the whole
residual, with sigma clipping.

Wenuray needs Pyralysis 4.0.0 or later: earlier versions grid the residual image, which gives
each round's noise and peak S/N, a few percent of the peak off around bright emission
([clirai/pyralysis#414](https://gitlab.com/clirai/pyralysis/-/work_items/414)). The conda files and the Docker images install it with
Wenuray, on CPU or GPU ([Installation](installation.md#with-conda-or-micromamba)); with pip,
`pip install "wenuray[pyralysis]"`, with SKA's index for its `ska-ost-array-config`
(`--extra-index-url https://artefact.skao.int/repository/pypi-internal/simple`).

A `Selection(uvrange=...)` works with Pyralysis in metres or km (e.g. `"<3090m"`, the form the
Nyquist check suggests); a range in wavelengths is refused, since it depends on each channel's
frequency.

Each reconstruction runs in a worker process of its own, since CASA's casacore and Pyralysis's
can't share one; by default with the same Python as Wenuray. The worker imports neither Wenuray nor
CASA, so `WENURAY_PYRALYSIS_PYTHON` can point it to another Python with Pyralysis, if you keep
Pyralysis elsewhere. The run record takes Pyralysis's version, and its environment's, from the
worker.

Numba needs OpenMP's runtime (`libgomp1`, present on most systems and in Wenuray's images) or TBB
for Pyralysis's parallel kernels; Wenuray checks for it when the imager is created.

## Your own imager

Subclass `Imager` and implement `_reconstruct`, wrap a function in `CallableImager`, or register it
under the `wenuray.imagers` entry point to build it by name (`type = "..."` in a recipe).
`wenuray.testing.ImagerContractSuite` checks that it follows the contract.

If your imager's model varies with frequency (a spectral index, Taylor terms, a cube), override the
`models_spectrum` property to return `True`. Otherwise Wenuray assumes a flat spectrum and warns
before amplitude steps that would absorb the source's spectrum.
