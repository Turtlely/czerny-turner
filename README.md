# czerny-turner

2D ray-tracing simulation for a Czerny-Turner style spectrometer layout.

Implemented optical elements:
- Directed and multispectral sources with angular divergence.
- Concave mirrors with finite aperture and spherical reflection geometry.
- Diffraction grating with multi-order splitting and wavelength-dependent efficiency support.
- Linear detector with active region and ruler coordinates.
- Wavefront probe plane for focus diagnostics.

## Run

```bash
python main.py
```

The script can generate:
- Raytrace images in `ray_tracing/`
- Schematic image in `optical-schematic/`
- Performance plots and report in `spectrometer_stats/`

## Visuals

Ray tracing output:

![Ray trace output](ray_tracing/raytrace_output.png)

Configuration schematic:

![Optical schematic](optical-schematic/optical_schematic.png)

Sensitivity scan:

![Sensitivity](spectrometer_stats/sensitivity_vs_wavelength.png)

Wavefront/focus geometry:

![Wavefront geometry](spectrometer_stats/wavefront_geometry.png)

Wavelength vs detector position:

![Wavelength vs position](spectrometer_stats/wavelength_vs_detector_position.png)

## Configure the scene

Edit `build_spectrometer_scene()` in `main.py`.

Key source and optical parameters are also exposed as top-level constants in `main.py`.

## Math behind resolution and statistics

This version uses an optical-fiber source model, so there is no slit-limited term in the reported resolution.

### 1) Throughput

For scan sample index $i$:

$$
P_{\mathrm{in}} = \sum_i \text{incident\_power}_i,
\qquad
P_{\mathrm{det}} = \sum_i \text{detected\_power}_i,
\qquad
\eta = \frac{P_{\mathrm{det}}}{P_{\mathrm{in}}}
$$

and

$$
	ext{throughput\_percent} = 100\eta.
$$

### 2) Dispersion

Using traced chief-ray detector positions:

$$
\left(\frac{\mathrm{d}u}{\mathrm{d}\lambda}\right)_k
\approx
\frac{u_{k+1}-u_k}{\lambda_{k+1}-\lambda_k}.
$$

The report stores median linear dispersion in mm/nm and its inverse in nm/mm.

### 3) Pixel-limited resolution

Per your requested definition:

$$
\Delta\lambda_{\mathrm{pixel}}
=
\frac{w_{\mathrm{pixel}}}{\operatorname{median}(\mathrm{d}u/\mathrm{d}\lambda)}
$$

where $w_{\mathrm{pixel}}$ is detector pixel width in mm.

### 4) Grating- and detector-based resolution terms

Grating-limited term:

$$
\Delta\lambda_{\mathrm{grating},k} = \frac{\lambda_k}{|m|N},
\qquad
N = W_{\mathrm{illum}}\,g.
$$

Detector-observed term uses traced spot width at each wavelength and local inverse dispersion.

Combined term is in quadrature:

$$
\Delta\lambda_{\mathrm{combined},k}
=
\sqrt{\Delta\lambda_{\mathrm{detector},k}^2 + \Delta\lambda_{\mathrm{grating},k}^2}.
$$

### 5) Incident lengths on optics

The report also includes incident footprint lengths for M1, grating, M2, and detector.

Using your notation and geometry:

$$
w_c = 2f_c\cos(\theta_c)\tan(\theta_d)
$$

$$
w_g = w_c\cos(\theta_c)
$$

$$
\beta = \sin^{-1}\!\left(\frac{m\lambda}{a} - \sin(\alpha)\right)
$$

$$
w_f = w_g\frac{\cos\beta}{\cos\alpha}
$$

$$
w_p = \frac{2\lambda f_f}{w_f}\cos^2(\theta_f)
$$

Interpretation:
- $w_c$: incident footprint estimate at the collimating mirror.
- $w_g$: footprint at the grating.
- $w_f$: footprint at the focusing mirror.
- $w_p$: diffraction-limited width estimate from your model.

In the code/report, incident lengths are reported in mm and clipped by each optic aperture where applicable.

### 6) Constants from your example

$$
f_f = 75\times10^{-3},
\qquad
	heta_f = 0.174533,
\qquad
\alpha = 0.15708
$$

$$
m=1,
\qquad
a = \frac{1}{300}\times10^{-3}
$$

$$
f_c = 50\times10^{-3},
\qquad
	heta_c = 0.0872665,
\qquad
\lambda = 500\times10^{-9},
\qquad
	heta_d = 0.122173.
$$

## Notes and limits

- Units: mm, nm, degrees.
- 2D geometric model: captures geometric aberration trends but not full 3D aberrations, polarization, or full wave-optics PSF propagation.
- Resolution terms that depend on traced detector spots are sensitive to focus and alignment.

