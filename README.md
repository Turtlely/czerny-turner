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

All formulas below correspond directly to the values written into `spectrometer_stats/spectrometer_results.txt`.

### 1) Throughput and brightness

For each scanned wavelength sample `i`:

- `incident_power_i`: total source power emitted for that wavelength in the scan.
- `detected_power_i`: summed intensity of detector hits for that wavelength.

Totals:

$$
P_{\text{in}} = \sum_i \text{incident\_power}_i,
\qquad
P_{\text{det}} = \sum_i \text{detected\_power}_i
$$

Throughput:

$$
\eta = \frac{P_{\text{det}}}{P_{\text{in}}},
\qquad
	ext{throughput\_percent} = 100\,\eta
$$

### 2) Dispersion from traced chief-ray positions

For each wavelength, the strongest detector hit gives `chief_u_mm`.

Between neighboring wavelength samples:

$$
\left(\frac{\mathrm{d}u}{\mathrm{d}\lambda}\right)_k \approx \frac{u_{k+1}-u_k}{\lambda_{k+1}-\lambda_k}
$$

The report uses medians:

- `dispersion_mm_per_nm = median(|du/d\lambda|)`
- `dispersion_nm_per_mm = median(|d\lambda/du|)`

### 3) Pixel-limited spectral width

With detector pixel spatial size `p_mm = RESOLUTION_SPATIAL_MM` and local inverse dispersion
`(d\lambda/du)_k`:

$$
\Delta\lambda_{\text{pixel},k} = \left|\frac{d\lambda}{du}\right|_k p_{\text{mm}}
$$

Reported value:

$$
\Delta\lambda_{\text{pixel}} = \operatorname{median}_k\left(\Delta\lambda_{\text{pixel},k}\right)
$$

### 4) Geometric slit-limited width (anamorphic)

For each wavelength, the model computes grating output angle `\beta` from the grating equation term:

$$
\sin\beta = m\,\frac{\lambda}{d} - \sin\alpha
$$

Anamorphic magnification term:

$$
M_{\text{ana}}(\lambda) = \frac{f_{\text{cam}}}{f_{\text{coll}}}\,\frac{\cos\alpha}{\cos\beta}
$$

Effective slit image blur at detector:

$$
w_{\text{slit,img}}(\lambda) = \text{SLIT\_IMAGE\_MAGNIFICATION}\cdot M_{\text{ana}}(\lambda)\cdot w_{\text{slit}}
$$

Converted to spectral width:

$$
\Delta\lambda_{\text{slit},k} = \left|\frac{d\lambda}{du}\right|_k\,w_{\text{slit,img}}(\lambda_k)
$$

Reported:

$$
\Delta\lambda_{\text{slit}} = \operatorname{median}_k\left(\Delta\lambda_{\text{slit},k}\right)
$$

### 5) Detector-observed width from traced spot size

For each wavelength, detector hits form an intensity-weighted spatial distribution.

Weighted mean and variance of detector position `u`:

$$
\bar{u} = \frac{\sum_j I_j u_j}{\sum_j I_j},
\qquad
\sigma_u^2 = \frac{\sum_j I_j (u_j-\bar{u})^2}{\sum_j I_j}
$$

FWHM spot size:

$$
	ext{spot\_fwhm\_mm} = 2.355\,\sigma_u
$$

Detector effective spatial blur at each wavelength uses the larger of pixel size and measured spot:

$$
w_{\text{det,eff},k} = \max\left(p_{\text{mm}},\,\text{spot\_fwhm\_mm}(\lambda_k)\right)
$$

Then:

$$
\Delta\lambda_{\text{det},k} = \left|\frac{d\lambda}{du}\right|_k\,w_{\text{det,eff},k}
$$

Reported:

$$
\Delta\lambda_{\text{detector}} = \operatorname{median}_k\left(\Delta\lambda_{\text{det},k}\right)
$$

This is the key term that captures defocus effects seen by the detector.

### 6) Grating-aperture diffraction limit

Illuminated grooves:

$$
N = W_{\text{illum}}\cdot g
$$

where:
- `W_illum = GRATING_ILLUMINATED_WIDTH_MM`
- `g = GRATING_GROOVES_PER_MM`

Per wavelength diffraction-limited width:

$$
\Delta\lambda_{\text{grating},k} = \frac{\lambda_k}{|m|N}
$$

Reported:

$$
\Delta\lambda_{\text{grating}} = \operatorname{median}_k\left(\Delta\lambda_{\text{grating},k}\right)
$$

### 7) Combined reported spectral resolution

The current combined model uses detector-observed blur and grating limit in quadrature:

$$
\Delta\lambda_{\text{combined},k} = \sqrt{\Delta\lambda_{\text{det},k}^2 + \Delta\lambda_{\text{grating},k}^2}
$$

Reported summary values:

$$
\Delta\lambda_{\text{combined}} = \operatorname{median}_k(\Delta\lambda_{\text{combined},k})
$$

and also min/max across wavelength scan.

### 8) Resolving powers

At central wavelength `\lambda_c`:

$$
R_x = \frac{\lambda_c}{\Delta\lambda_x}
$$

for `x \in {pixel, slit, detector, grating, combined}`.

### 9) Convolution sigma

An equivalent Gaussian sigma from combined FWHM:

$$
\sigma_{\lambda} = \frac{\Delta\lambda_{\text{combined}}}{2.355}
$$

### 10) Wavefront curvature radius

From probe samples `(u,\theta)`:

$$
R \approx \left|\frac{\Delta u}{\Delta\theta_{\text{rad}}}\right|
$$

The report uses the median of pairwise local estimates.

### 11) Focus fit and detector adjustment stats

For each wavelength, a focus point is estimated by least-squares intersection of traced probe rays.

From those focus points:

- `wavefront_focus_plane_offset_mm`: signed focus offset along detector normal.
- Fit line vs detector-side probe coordinate:

$$
y = s x + b
$$

Reported:
- `focus_fit_slope_mm_per_mm = s`
- `focus_fit_intercept_mm = b`

Recommended detector corrections:
- Forward/back shift from mean signed offset magnitude.
- Rotation correction from small-angle flattening:

$$
\Delta\theta \approx -\arctan(s)
$$

## Notes and limits

- Units: mm, nm, degrees.
- 2D geometric model: captures geometric aberration trends but not full 3D aberrations, polarization, or full wave-optics PSF propagation.
- Resolution terms that depend on traced detector spots are sensitive to focus and alignment.

