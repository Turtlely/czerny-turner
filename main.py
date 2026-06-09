"""2D ray tracing simulation for a Czerny-Turner style optical layout.

Features:
- Directed sources with wavelength and angular width.
- Concave mirrors with aperture diameter and focal length.
- Diffraction gratings with finite width and groove density.
- Linear detectors that accumulate hit data.

All coordinates use millimeters. Angles use degrees.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from math import asin, atan2, ceil, cos, degrees, exp, floor, radians, sin, sqrt, tan
from pathlib import Path
from statistics import median
from typing import Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc
from matplotlib.ticker import MultipleLocator


EPS = 1e-6

CSV_DIR = Path("csv")
RAY_TRACING_DIR = Path("ray_tracing")
OPTICAL_SCHEMATIC_DIR = Path("optical-schematic")
SPECTRAL_TESTING_DIR = Path("spectral_testing")
SPECTROMETER_STATS_DIR = Path("spectrometer_stats")

SOURCE_SPECTRUM_CSV = CSV_DIR / "solar.csv"
MIRROR_REFLECTANCE_CSV = CSV_DIR / "mirror_reflectance.csv"
GRATING_EFFICIENCY_CSV = CSV_DIR / "grating_efficiency.csv"

# =============================
# User-Definable Parameters
# =============================
# Runtime flags
USE_PREVIOUS_SPECTRAL_TESTING = True
GENERATE_CALIBRATION = False
GENERATE_RAYTRACE_IMAGES = True
SPECTRAL_TEST_ENABLED = False
CONFIGURATION_STATS_ENABLED = False

# Spectral testing inputs
PREVIOUS_SPECTRAL_CALIBRATION_CSV = CSV_DIR / "detector_calibration.csv"
NEW_SOURCE_SPECTRUM_CSV = SOURCE_SPECTRUM_CSV

# Optical geometry and source setup
X_S_MM = -30
THETA_DIVERGENCE_DEG = 2*7#12.71

L_SC_MM = 49.4
THETA_C_DEG = 7#8.59

L_CG_MM = 49.0-3
ALPHA_DEG =  -9

L_GF_MM = 50#25
THETA_GF_DEG = -22#-35#32.0
THETA_F_DEG = 15#-20#-17.5

L_FD_MM = -0.004064531-0.442206834-0.003629830-1.440793729-0.000000021-0.000356032-1.090646120+1.010280915+40+34.881788595-0.737981071+0.526198291-1.514239021+0.039991632-0.000238014+1.440529489+0.003745633
THETA_D_DEG = -0.008926662+0.412673245+0.000196658-0.00844144+0.355654343-0.000537599+0.028220701+0.748188746+3.373555562-0.148041604-4.291625497+0.023501096-0.000551182-0.366088131+0.01113594

# Component dimensions and properties
SOURCE_RAY_COUNT = 3
# For multispectral emitters, each wavelength uses a full angular fan.
SOURCE_ANGULAR_SAMPLES_PER_WAVELENGTH = 20
SOURCE_POWER = 1.0
SOURCE_ROTATION_DEG = 0.0

M1_DIAMETER_MM = 12.7
M1_THICKNESS_MM = 3.2
M1_FOCAL_LENGTH_MM = 50.0
M1_REFLECTIVITY = 1.0

M2_DIAMETER_MM = 25.4
M2_THICKNESS_MM = 6.5
M2_FOCAL_LENGTH_MM = 75.0
M2_REFLECTIVITY = 1.0

GRATING_WIDTH_MM = 12.7
GRATING_THICKNESS_MM = 6.0
GRATING_GROOVES_PER_MM = 600.0
GRATING_ORDERS = (1,1)
GRATING_EFFICIENCY = {-1: 0.9, 0: 0.05, 1: 0.05}
# Holographic grating leakage fractions from the non--1 residual efficiency.
HOLO_ZERO_ORDER_REMAINING_SHARE = 0.25
HOLO_PLUS1_ORDER_REMAINING_SHARE = 0.06
HOLO_HIGHER_ORDER_REMAINING_SHARE = 0.04

DETECTOR_BASE_WIDTH_MM = 25.6#29.1
DETECTOR_WIDTH_SCALE = 1
DETECTOR_ACTIVE_U_MIN_MM = -16.6+4
DETECTOR_ACTIVE_U_MAX_MM = DETECTOR_ACTIVE_U_MIN_MM+DETECTOR_BASE_WIDTH_MM
DETECTOR_RULER_ZERO_AT_MAX_END = True

SLIT_WIDTH_UM = 20.0
SLIT_HEIGHT_MM = 3.0

SENSITIVITY_WL_MIN_NM = 200.0
SENSITIVITY_WL_MAX_NM = 500.0
SENSITIVITY_WL_STEP_NM = 1.0
WAVEFRONT_PROBE_OFFSET_MM = 5.0
# Use a wide analysis plane so focal estimation is not clipped by detector active width.
WAVEFRONT_PROBE_WIDTH_MM = 120.0
# Temporary debug overlay: fitted focal points on raytrace output.
PLOT_FOCAL_POINTS_ON_RAYTRACE = True
FOCAL_POINT_OVERLAY_WL_STEP_NM = 20.0

# Raytrace image synthetic spectrum setup
RAYTRACE_SYNTHETIC_WL_MIN_NM = 200.0
RAYTRACE_SYNTHETIC_WL_MAX_NM = 500.0
RAYTRACE_SYNTHETIC_WL_COUNT = SOURCE_RAY_COUNT
RAYTRACE_SYNTHETIC_ANGULAR_COUNT = SOURCE_ANGULAR_SAMPLES_PER_WAVELENGTH

# Plot/canvas defaults
SCENE_VIEW_CENTER = (0.0, 10.0)
SCENE_VIEW_SIZE = (80.0, 100.0)
SCENE_CANVAS_SIZE = (1000, 1000)
RAYTRACE_BACKGROUND_COLOR = "#d1d5db"
OVERLAP_MIX_BIN_MM = 0.22
OVERLAP_MIX_MIN_COUNT = 3
OVERLAP_MIX_MIN_WL_SPAN_NM = 120.0

# Performance analysis assumptions
# User-provided detector pixel width in microns.
DETECTOR_PIXEL_WIDTH_UM = 25.0  # was 8.0
RESOLUTION_SPATIAL_MM = DETECTOR_PIXEL_WIDTH_UM * 1e-3
# Slit-image magnification from entrance slit to detector plane (camera arm imaging term).
SLIT_IMAGE_MAGNIFICATION = 1.0
# Dominant diffraction order used for grating-limited resolving-power estimate.
GRATING_PRIMARY_ORDER = -1
# Estimated illuminated grating footprint along grooves (sets N for lambda/(mN)).
GRATING_ILLUMINATED_WIDTH_MM = min(
	GRATING_WIDTH_MM,
	M1_DIAMETER_MM,
	2.0 * M1_FOCAL_LENGTH_MM * tan(radians(THETA_DIVERGENCE_DEG / 2.0)),
)

# Output files
RAYTRACE_OUTPUT_PNG = RAY_TRACING_DIR / "raytrace_output.png"
RAYTRACE_MONO_OUTPUT_PNG = RAY_TRACING_DIR / "raytrace_monochrome.png"
OPTICAL_SCHEMATIC_OUTPUT_PNG = OPTICAL_SCHEMATIC_DIR / "optical_schematic.png"

SOURCE_SPECTRUM_OUTPUT_FILENAME = "source_spectrum_plot.png"
DETECTOR_OUTPUT_FILENAME = "detector_output_plot.png"
SPECTRUM_OVERLAP_OUTPUT_FILENAME = "spectrum_overlap_plot.png"
DETECTOR_CALIBRATION_CSV = CSV_DIR / "detector_calibration.csv"
DETECTOR_CALIBRATION_OUTPUT_FILENAME = "detector_calibration_plot.png"
DETECTOR_CALIBRATION_SPECTRALTEST_OUTPUT_FILENAME = "detector_calibration_plot_spectraltest.png"

SOURCE_SPECTRALTEST_OUTPUT_FILENAME = "source_spectrum_plot_spectraltest.png"
DETECTOR_SPECTRALTEST_OUTPUT_FILENAME = "detector_output_plot_spectraltest.png"
SPECTRUM_OVERLAP_SPECTRALTEST_OUTPUT_FILENAME = "spectrum_overlap_plot_spectraltest.png"
WAVELENGTH_VS_POSITION_OUTPUT_FILENAME = "wavelength_vs_detector_position.png"
SENSITIVITY_OUTPUT_FILENAME = "sensitivity_vs_wavelength.png"
RESULTS_REPORT_FILENAME = "spectrometer_results.txt"
WAVEFRONT_GEOMETRY_OUTPUT_FILENAME = "wavefront_geometry.png"
WAVEFRONT_FOCAL_SPOT_OUTPUT_FILENAME = "wavefront_focal_spot_vs_wavelength.png"
DETECTOR_HISTOGRAM_OUTPUT_FILENAME = "detector_position_histogram.png"

# Detector histogram settings used for spot-shape/FWHM analysis.
DETECTOR_HIST_BIN_WIDTH_UM = DETECTOR_PIXEL_WIDTH_UM
# Peak classification rule: hits within this spacing belong to the same peak cluster.
DETECTOR_PEAK_CLUSTER_WIDTH_MM = 1.0


def v_add(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
	return (a[0] + b[0], a[1] + b[1])


def spectral_output_dir_for_source(source_csv: str) -> Path:
	return SPECTRAL_TESTING_DIR / Path(source_csv).stem


def configuration_stats_output_dir() -> Path:
	return SPECTROMETER_STATS_DIR


def v_sub(a: Tuple[float, float], b: Tuple[float, float]) -> Tuple[float, float]:
	return (a[0] - b[0], a[1] - b[1])


def v_scale(a: Tuple[float, float], s: float) -> Tuple[float, float]:
	return (a[0] * s, a[1] * s)


def v_dot(a: Tuple[float, float], b: Tuple[float, float]) -> float:
	return a[0] * b[0] + a[1] * b[1]


def v_len(a: Tuple[float, float]) -> float:
	return sqrt(v_dot(a, a))


def v_norm(a: Tuple[float, float]) -> Tuple[float, float]:
	length = v_len(a)
	if length < EPS:
		return (1.0, 0.0)
	return (a[0] / length, a[1] / length)


def v_perp(a: Tuple[float, float]) -> Tuple[float, float]:
	return (-a[1], a[0])


def angle_to_dir(angle_deg: float) -> Tuple[float, float]:
	a = radians(angle_deg)
	return (cos(a), sin(a))


def reflect(direction: Tuple[float, float], normal: Tuple[float, float]) -> Tuple[float, float]:
	# Mirror reflection over the local surface normal.
	d = v_norm(direction)
	n = v_norm(normal)
	return v_norm(v_sub(d, v_scale(n, 2.0 * v_dot(d, n))))


def clamp01(x: float) -> float:
	return max(0.0, min(1.0, x))


def evenly_spaced_offsets(angular_width_deg: float, count: int) -> List[float]:
	if count <= 0:
		return []
	if count == 1:
		return [0.0]
	half = angular_width_deg / 2.0
	step = angular_width_deg / (count - 1)
	return [(-half + i * step) for i in range(count)]


@dataclass
class SpectrumCurve:
	points: List[Tuple[float, float]]

	@classmethod
	def from_csv(cls, filepath: str, x_key: str, y_key: str) -> "SpectrumCurve":
		points: List[Tuple[float, float]] = []
		with open(filepath, "r", encoding="utf-8") as f:
			reader = csv.DictReader(f)
			for row in reader:
				if x_key not in row or y_key not in row:
					continue
				try:
					x = float(row[x_key])
					y = float(row[y_key])
				except (TypeError, ValueError):
					continue
				points.append((x, y))
		if not points:
			raise ValueError(f"No usable rows in spectrum CSV: {filepath}")
		points.sort(key=lambda p: p[0])
		return cls(points=points)

	def value(self, wavelength_nm: float) -> float:
		if not self.points:
			return 0.0
		if wavelength_nm <= self.points[0][0]:
			return self.points[0][1]
		if wavelength_nm >= self.points[-1][0]:
			return self.points[-1][1]
		for i in range(len(self.points) - 1):
			x0, y0 = self.points[i]
			x1, y1 = self.points[i + 1]
			if x0 <= wavelength_nm <= x1:
				t = (wavelength_nm - x0) / (x1 - x0)
				return y0 + (y1 - y0) * t
		return self.points[-1][1]

	def as_fraction(self, wavelength_nm: float) -> float:
		v = self.value(wavelength_nm)
		if v > 1.0:
			v *= 0.01
		return clamp01(v)

	def sample_wavelengths(self, count: int) -> List[float]:
		if count <= 0:
			return []
		if count == 1:
			return [0.5 * (self.points[0][0] + self.points[-1][0])]
		x_min = self.points[0][0]
		x_max = self.points[-1][0]
		step = (x_max - x_min) / (count - 1)
		return [x_min + i * step for i in range(count)]


@dataclass
class Ray:
	origin: Tuple[float, float]
	direction: Tuple[float, float]
	wavelength_nm: float
	intensity: float
	bounces: int = 0
	path: List[Tuple[float, float]] = field(default_factory=list)
	first_dispersion_path_index: Optional[int] = None
	last_component_id: Optional[str] = None


@dataclass
class Hit:
	distance: float
	point: Tuple[float, float]
	component: "OpticalElement"
	normal: Tuple[float, float]
	tangent: Tuple[float, float]


class OpticalElement:
	id: str

	def intersect(self, ray: Ray) -> Optional[Hit]:
		raise NotImplementedError

	def interact(self, ray: Ray, hit: Hit) -> List[Ray]:
		raise NotImplementedError


class RaySource(Protocol):
	id: str
	position: Tuple[float, float]
	rotation_deg: float

	def emit(self) -> List[Ray]:
		...


@dataclass
class DirectedSource:
	id: str
	position: Tuple[float, float]
	rotation_deg: float
	angular_width_deg: float
	wavelength_nm: float
	ray_count: int
	power: float = 1.0

	def emit(self) -> List[Ray]:
		if self.ray_count <= 0:
			return []
		rays: List[Ray] = []
		if self.ray_count == 1:
			offsets = [0.0]
		else:
			half = self.angular_width_deg / 2.0
			step = self.angular_width_deg / (self.ray_count - 1)
			offsets = [(-half + i * step) for i in range(self.ray_count)]

		for off in offsets:
			direction = angle_to_dir(self.rotation_deg + off)
			rays.append(
				Ray(
					origin=self.position,
					direction=v_norm(direction),
					wavelength_nm=self.wavelength_nm,
					intensity=self.power / self.ray_count,
					path=[self.position],
					last_component_id=self.id,
				)
			)
		return rays


@dataclass
class MultiSpectralSource:
	id: str
	position: Tuple[float, float]
	rotation_deg: float
	angular_width_deg: float
	ray_count: int
	spectrum_csv: str
	angular_count: int = 1
	power: float = 1.0
	spectrum_x_key: str = "wavelength_nm"
	spectrum_y_key: str = "intensity"
	min_wavelength_nm: Optional[float] = None
	max_wavelength_nm: Optional[float] = None

	def emit(self) -> List[Ray]:
		curve = SpectrumCurve.from_csv(self.spectrum_csv, self.spectrum_x_key, self.spectrum_y_key)
		if self.ray_count <= 0:
			return []

		wl_min = curve.points[0][0]
		wl_max = curve.points[-1][0]
		if self.min_wavelength_nm is not None:
			wl_min = float(self.min_wavelength_nm)
		if self.max_wavelength_nm is not None:
			wl_max = float(self.max_wavelength_nm)
		if wl_max < wl_min:
			return []

		if self.ray_count == 1:
			wavelengths = [0.5 * (wl_min + wl_max)]
		else:
			w_step = (wl_max - wl_min) / (self.ray_count - 1)
			wavelengths = [wl_min + i * w_step for i in range(self.ray_count)]
		weights = [max(0.0, curve.value(wl)) for wl in wavelengths]
		total_weight = sum(weights)
		if total_weight <= EPS:
			return []

		angular_count = max(1, self.angular_count)
		offsets = evenly_spaced_offsets(self.angular_width_deg, angular_count)

		rays: List[Ray] = []
		for wl, w in zip(wavelengths, weights):
			if w <= 0.0:
				continue
			wl_power = self.power * (w / total_weight)
			ray_intensity = wl_power / angular_count
			for off in offsets:
				direction = angle_to_dir(self.rotation_deg + off)
				rays.append(
					Ray(
						origin=self.position,
						direction=v_norm(direction),
						wavelength_nm=wl,
						intensity=ray_intensity,
						path=[self.position],
						last_component_id=self.id,
					)
				)
		return rays


@dataclass
class UniformSpectralSource:
	id: str
	position: Tuple[float, float]
	rotation_deg: float
	angular_width_deg: float
	ray_count: int
	min_wavelength_nm: float
	max_wavelength_nm: float
	angular_count: int = 1
	power: float = 1.0

	def emit(self) -> List[Ray]:
		if self.ray_count <= 0:
			return []

		if self.ray_count == 1:
			wavelengths = [0.5 * (self.min_wavelength_nm + self.max_wavelength_nm)]
		else:
			w_step = (self.max_wavelength_nm - self.min_wavelength_nm) / (self.ray_count - 1)
			wavelengths = [self.min_wavelength_nm + i * w_step for i in range(self.ray_count)]

		angular_count = max(1, self.angular_count)
		offsets = evenly_spaced_offsets(self.angular_width_deg, angular_count)
		ray_intensity = self.power / (len(wavelengths) * angular_count)
		rays: List[Ray] = []
		for wl in wavelengths:
			for off in offsets:
				direction = angle_to_dir(self.rotation_deg + off)
				rays.append(
					Ray(
						origin=self.position,
						direction=v_norm(direction),
						wavelength_nm=wl,
						intensity=ray_intensity,
						path=[self.position],
						last_component_id=self.id,
					)
				)
		return rays


@dataclass
class LinearElement(OpticalElement):
	id: str
	position: Tuple[float, float]
	rotation_deg: float
	width_mm: float

	def tangent(self) -> Tuple[float, float]:
		return v_norm(angle_to_dir(self.rotation_deg))

	def normal(self) -> Tuple[float, float]:
		return v_perp(self.tangent())

	def endpoints(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
		t = self.tangent()
		half = self.width_mm / 2.0
		return (v_sub(self.position, v_scale(t, half)), v_add(self.position, v_scale(t, half)))

	def intersect(self, ray: Ray) -> Optional[Hit]:
		if ray.last_component_id == self.id:
			return None

		p = ray.origin
		d = v_norm(ray.direction)
		c = self.position
		n = self.normal()
		t = self.tangent()

		denom = v_dot(d, n)
		if abs(denom) < EPS:
			return None

		s = v_dot(v_sub(c, p), n) / denom
		if s <= EPS:
			return None

		hit_point = v_add(p, v_scale(d, s))
		u = v_dot(v_sub(hit_point, c), t)
		if abs(u) > self.width_mm / 2.0 + EPS:
			return None

		return Hit(distance=s, point=hit_point, component=self, normal=n, tangent=t)


@dataclass
class ConcaveMirror(OpticalElement):
	id: str
	position: Tuple[float, float]
	axis_deg: float
	diameter_mm: float
	focal_length_mm: float
	reflectivity: float = 1.0
	reflectance_curve: Optional[SpectrumCurve] = None

	def axis(self) -> Tuple[float, float]:
		return v_norm(angle_to_dir(self.axis_deg))

	def tangent_at_vertex(self) -> Tuple[float, float]:
		return v_perp(self.axis())

	def radius(self) -> float:
		return 2.0 * self.focal_length_mm

	def center(self) -> Tuple[float, float]:
		return v_add(self.position, v_scale(self.axis(), self.radius()))

	def endpoints(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
		t = self.tangent_at_vertex()
		half = self.diameter_mm / 2.0
		return (v_sub(self.position, v_scale(t, half)), v_add(self.position, v_scale(t, half)))

	def intersect(self, ray: Ray) -> Optional[Hit]:
		if ray.last_component_id == self.id:
			return None

		p0 = ray.origin
		d = v_norm(ray.direction)
		cc = self.center()
		rr = self.radius()

		oc = v_sub(p0, cc)
		a = v_dot(d, d)
		b = 2.0 * v_dot(oc, d)
		c = v_dot(oc, oc) - rr * rr
		disc = b * b - 4.0 * a * c
		if disc < 0.0:
			return None

		sqrt_disc = sqrt(disc)
		s1 = (-b - sqrt_disc) / (2.0 * a)
		s2 = (-b + sqrt_disc) / (2.0 * a)
		candidates = [s for s in (s1, s2) if s > EPS]
		if not candidates:
			return None

		s_hit = min(candidates)
		point = v_add(p0, v_scale(d, s_hit))

		# Aperture clipping: only the finite diameter around mirror vertex is reflective.
		t_vertex = self.tangent_at_vertex()
		aperture_coord = v_dot(v_sub(point, self.position), t_vertex)
		if abs(aperture_coord) > self.diameter_mm / 2.0 + EPS:
			return None

		normal = v_norm(v_sub(point, cc))
		tangent = v_perp(normal)
		return Hit(distance=s_hit, point=point, component=self, normal=normal, tangent=tangent)

	def interact(self, ray: Ray, hit: Hit) -> List[Ray]:
		reflected = reflect(ray.direction, hit.normal)
		refl = self.reflectivity
		if self.reflectance_curve is not None:
			refl *= self.reflectance_curve.as_fraction(ray.wavelength_nm)
		next_ray = Ray(
			origin=v_add(hit.point, v_scale(reflected, EPS * 10.0)),
			direction=reflected,
			wavelength_nm=ray.wavelength_nm,
			intensity=ray.intensity * clamp01(refl),
			bounces=ray.bounces + 1,
			path=ray.path + [hit.point],
			first_dispersion_path_index=ray.first_dispersion_path_index,
			last_component_id=self.id,
		)
		return [next_ray]


@dataclass
class DiffractionGrating(LinearElement):
	grooves_per_mm: float = 1200.0
	orders: Sequence[int] = (-1, 0, 1)
	efficiency: Dict[int, float] = field(default_factory=dict)
	efficiency_curve_minus1: Optional[SpectrumCurve] = None

	def interact(self, ray: Ray, hit: Hit) -> List[Ray]:
		d = 1.0 / self.grooves_per_mm  # Groove spacing in mm.
		lam = ray.wavelength_nm * 1e-6  # nm -> mm

		t = hit.tangent
		n = hit.normal
		dir_in = v_norm(ray.direction)
		k_t_in = v_dot(dir_in, t)
		k_n_in = v_dot(dir_in, n)

		base_minus1: Optional[float] = None
		if self.efficiency_curve_minus1 is not None:
			base_minus1 = self.efficiency_curve_minus1.as_fraction(ray.wavelength_nm)
		remaining_eff = max(0.0, 1.0 - (base_minus1 if base_minus1 is not None else 0.0))

		valid: List[Tuple[int, Tuple[float, float], float]] = []
		for m in self.orders:
			k_t_out = k_t_in + (m * lam / d)
			if abs(k_t_out) > 1.0:
				continue
			k_n_mag = sqrt(max(0.0, 1.0 - k_t_out * k_t_out))
			k_n_out = -k_n_mag if k_n_in > 0 else k_n_mag
			out_dir = v_norm(v_add(v_scale(t, k_t_out), v_scale(n, k_n_out)))
			if base_minus1 is not None:
				if m == -1:
					eff = base_minus1
				elif m == 0:
					eff = remaining_eff * HOLO_ZERO_ORDER_REMAINING_SHARE
				elif m == 1:
					eff = remaining_eff * HOLO_PLUS1_ORDER_REMAINING_SHARE
				else:
					eff = remaining_eff * HOLO_HIGHER_ORDER_REMAINING_SHARE / max(1, abs(m))
			else:
				eff = max(0.0, self.efficiency.get(m, 1.0))
			valid.append((m, out_dir, eff))

		if not valid:
			return []

		weights = [max(0.0, w) for _, _, w in valid]
		if not any(w > EPS for w in weights):
			return []

		spawned: List[Ray] = []
		if base_minus1 is not None:
			total_eff = sum(weights)
			scale = 1.0 if total_eff <= 1.0 else (1.0 / total_eff)
			for (m, out_dir, w), w_pos in zip(valid, weights):
				portion = w_pos * scale
				if portion <= EPS:
					continue
				spawned.append(
					Ray(
						origin=v_add(hit.point, v_scale(out_dir, EPS * 10.0)),
						direction=out_dir,
						wavelength_nm=ray.wavelength_nm,
						intensity=ray.intensity * portion,
						bounces=ray.bounces + 1,
						path=ray.path + [hit.point],
						first_dispersion_path_index=(
							ray.first_dispersion_path_index
							if ray.first_dispersion_path_index is not None
							else len(ray.path)
						),
						last_component_id=f"{self.id}:m{m}",
					)
				)
			return spawned

		weight_sum = sum(weights)
		for (m, out_dir, w), w_pos in zip(valid, weights):
			portion = w_pos / weight_sum
			spawned.append(
				Ray(
					origin=v_add(hit.point, v_scale(out_dir, EPS * 10.0)),
					direction=out_dir,
					wavelength_nm=ray.wavelength_nm,
					intensity=ray.intensity * portion,
					bounces=ray.bounces + 1,
					path=ray.path + [hit.point],
					first_dispersion_path_index=(
						ray.first_dispersion_path_index
						if ray.first_dispersion_path_index is not None
						else len(ray.path)
					),
					last_component_id=f"{self.id}:m{m}",
				)
			)
		return spawned


@dataclass
class Filter(LinearElement):
	profile_csv: str = ""
	profile_x_key: str = "wavelength_nm"
	profile_y_key: str = "transmission_pct"
	transmission_curve: Optional[SpectrumCurve] = None

	def __post_init__(self) -> None:
		if self.transmission_curve is None and self.profile_csv:
			self.transmission_curve = SpectrumCurve.from_csv(self.profile_csv, self.profile_x_key, self.profile_y_key)

	def interact(self, ray: Ray, hit: Hit) -> List[Ray]:
		transmission = 1.0
		if self.transmission_curve is not None:
			transmission = self.transmission_curve.as_fraction(ray.wavelength_nm)
		next_ray = Ray(
			origin=v_add(hit.point, v_scale(v_norm(ray.direction), EPS * 10.0)),
			direction=v_norm(ray.direction),
			wavelength_nm=ray.wavelength_nm,
			intensity=ray.intensity * clamp01(transmission),
			bounces=ray.bounces + 1,
			path=ray.path + [hit.point],
			first_dispersion_path_index=ray.first_dispersion_path_index,
			last_component_id=self.id,
		)
		return [next_ray]


@dataclass
class LinearDetector(LinearElement):
	hits: List[Dict[str, float]] = field(default_factory=list)
	active_u_min_mm: Optional[float] = None
	active_u_max_mm: Optional[float] = None

	def __post_init__(self) -> None:
		half = self.width_mm / 2.0
		if self.active_u_min_mm is None:
			self.active_u_min_mm = -half
		if self.active_u_max_mm is None:
			self.active_u_max_mm = half

	def u_bounds(self) -> Tuple[float, float]:
		return (min(self.active_u_min_mm, self.active_u_max_mm), max(self.active_u_min_mm, self.active_u_max_mm))

	def contains_u(self, coord_mm: float) -> bool:
		u_min, u_max = self.u_bounds()
		return (u_min - EPS) <= coord_mm <= (u_max + EPS)

	def endpoints(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
		t = self.tangent()
		u_min, u_max = self.u_bounds()
		return (v_add(self.position, v_scale(t, u_min)), v_add(self.position, v_scale(t, u_max)))

	def ruler_value_mm(self, coord_mm: float) -> float:
		u_min, u_max = self.u_bounds()
		if DETECTOR_RULER_ZERO_AT_MAX_END:
			return u_max - coord_mm
		return coord_mm - u_min

	def intersect(self, ray: Ray) -> Optional[Hit]:
		if ray.last_component_id == self.id:
			return None

		p = ray.origin
		d = v_norm(ray.direction)
		c = self.position
		n = self.normal()
		t = self.tangent()

		denom = v_dot(d, n)
		if abs(denom) < EPS:
			return None

		s = v_dot(v_sub(c, p), n) / denom
		if s <= EPS:
			return None

		hit_point = v_add(p, v_scale(d, s))
		u = v_dot(v_sub(hit_point, c), t)
		if not self.contains_u(u):
			return None

		return Hit(distance=s, point=hit_point, component=self, normal=n, tangent=t)

	def interact(self, ray: Ray, hit: Hit) -> List[Ray]:
		coord = v_dot(v_sub(hit.point, self.position), hit.tangent)
		if not self.contains_u(coord):
			return []
		self.hits.append(
			{
				"position_mm": coord,
				"x_mm": hit.point[0],
				"y_mm": hit.point[1],
				"wavelength_nm": ray.wavelength_nm,
				"intensity": ray.intensity,
				"dir_x": v_norm(ray.direction)[0],
				"dir_y": v_norm(ray.direction)[1],
			}
		)
		return []


@dataclass
class WavefrontProbe(LinearElement):
	hits: List[Dict[str, float]] = field(default_factory=list)
	transparent: bool = True

	def interact(self, ray: Ray, hit: Hit) -> List[Ray]:
		u = v_dot(v_sub(hit.point, self.position), hit.tangent)
		self.hits.append(
			{
				"position_mm": u,
				"x_mm": hit.point[0],
				"y_mm": hit.point[1],
				"wavelength_nm": ray.wavelength_nm,
				"intensity": ray.intensity,
				"dir_x": v_norm(ray.direction)[0],
				"dir_y": v_norm(ray.direction)[1],
				"prev_component_id": ray.last_component_id,
			}
		)
		# Keep propagating so this acts like a transparent analysis plane.
		if not self.transparent:
			return []

		# Keep propagating so this acts like a transparent analysis plane.
		next_ray = Ray(
			origin=v_add(hit.point, v_scale(v_norm(ray.direction), EPS * 10.0)),
			direction=v_norm(ray.direction),
			wavelength_nm=ray.wavelength_nm,
			intensity=ray.intensity,
			bounces=ray.bounces + 1,
			path=ray.path + [hit.point],
			first_dispersion_path_index=ray.first_dispersion_path_index,
			last_component_id=self.id,
		)
		return [next_ray]


def trace(
	sources: Iterable[RaySource],
	elements: Sequence[OpticalElement],
	max_bounces: int = 8,
	intensity_cutoff: float = 1e-5,
) -> List[Ray]:
	active: List[Ray] = []
	for src in sources:
		active.extend(src.emit())

	terminated: List[Ray] = []

	while active:
		ray = active.pop(0)
		if ray.bounces >= max_bounces or ray.intensity < intensity_cutoff:
			terminated.append(ray)
			continue

		closest_hit: Optional[Hit] = None
		for elem in elements:
			hit = elem.intersect(ray)
			if hit is None:
				continue
			if closest_hit is None or hit.distance < closest_hit.distance:
				closest_hit = hit

		if closest_hit is None:
			ray.path.append(v_add(ray.origin, v_scale(v_norm(ray.direction), 400.0)))
			terminated.append(ray)
			continue

		spawned = closest_hit.component.interact(ray, closest_hit)
		if not spawned:
			ray.path.append(closest_hit.point)
			terminated.append(ray)
			continue
		active.extend(spawned)

	return terminated


def color_for_wavelength(wl_nm: float) -> str:
	# Rough visible mapping for SVG rendering.
	if wl_nm < 430:
		return "#6a5acd"
	if wl_nm < 490:
		return "#1f78ff"
	if wl_nm < 560:
		return "#00a884"
	if wl_nm < 590:
		return "#b9b800"
	if wl_nm < 650:
		return "#ff8f1f"
	return "#d63b3b"


def wavelength_to_rgba(wl_nm: float, alpha: float = 1.0) -> Tuple[float, float, float, float]:
	# Smooth wavelength coloring used for high-resolution spectrum shading.
	wl_clamped = max(380.0, min(780.0, wl_nm))
	t = (wl_clamped - 380.0) / 400.0
	r, g, b, _ = matplotlib.colormaps["turbo"](t)
	return (r, g, b, clamp01(alpha))


def summarize_detector_spike(detector: LinearDetector) -> str:
	if not detector.hits:
		return "No detector hits; spike analysis unavailable."
	by_wavelength: Dict[float, Dict[str, float]] = {}
	for hit in detector.hits:
		wl = hit["wavelength_nm"]
		prev = by_wavelength.get(wl)
		if prev is None or hit["intensity"] > prev["intensity"]:
			by_wavelength[wl] = hit
	peaks = [by_wavelength[k] for k in sorted(by_wavelength.keys())]
	if len(peaks) < 3:
		return "Insufficient wavelength samples for spike analysis."

	best_ratio = 0.0
	best_hit: Optional[Dict[str, float]] = None
	for i in range(1, len(peaks) - 1):
		left = peaks[i - 1]["intensity"]
		right = peaks[i + 1]["intensity"]
		baseline = max(EPS, 0.5 * (left + right))
		ratio = peaks[i]["intensity"] / baseline
		if ratio > best_ratio:
			best_ratio = ratio
			best_hit = peaks[i]

	if best_hit is None:
		return "No local spike detected."

	if best_ratio > 2.0:
		return (
			f"Strong local spike near {best_hit['wavelength_nm']:.1f} nm at detector u={best_hit['position_mm']:.3f} mm "
			f"(local ratio ~{best_ratio:.2f}). This is a physical local feature in sampled detector hits; "
			f"common causes are a narrow source/emission line near that wavelength or real throughput structure."
		)
	return (
		f"No strong numerical spike; largest local feature is {best_hit['wavelength_nm']:.1f} nm "
		f"(local ratio ~{best_ratio:.2f}), consistent with physical throughput variation."
	)


def sample_mirror_arc(element: ConcaveMirror, sample_count: int = 96) -> List[Tuple[float, float]]:
	# Parameterize the spherical mirror segment in local coordinates so we always draw
	# the aperture around the vertex, not the opposite side of the parent circle.
	radius = element.radius()
	half_aperture = element.diameter_mm / 2.0
	axis = element.axis()
	tangent = element.tangent_at_vertex()
	if sample_count < 2:
		sample_count = 2
	arc_points: List[Tuple[float, float]] = []
	for i in range(sample_count):
		u = -half_aperture + (2.0 * half_aperture) * (i / (sample_count - 1))
		u_clamped = max(-radius, min(radius, u))
		x_local = radius - sqrt(max(0.0, radius * radius - u_clamped * u_clamped))
		point = v_add(element.position, v_add(v_scale(axis, x_local), v_scale(tangent, u_clamped)))
		arc_points.append(point)
	return arc_points


def mirror_thickness_mm(element: ConcaveMirror) -> float:
	if abs(element.diameter_mm - M1_DIAMETER_MM) <= 0.05:
		return max(0.0, M1_THICKNESS_MM)
	if abs(element.diameter_mm - M2_DIAMETER_MM) <= 0.05:
		return max(0.0, M2_THICKNESS_MM)
	return 0.0


def draw_concave_mirror_with_thickness(ax: plt.Axes, element: ConcaveMirror, zorder_front: float = 4.0) -> None:
	front_arc = sample_mirror_arc(element)
	thickness_mm = mirror_thickness_mm(element)
	if thickness_mm > EPS:
		axis = element.axis()
		back_arc = [v_sub(p, v_scale(axis, thickness_mm)) for p in front_arc]
		fill_poly = front_arc + list(reversed(back_arc))
		ax.fill(
			[p[0] for p in fill_poly],
			[p[1] for p in fill_poly],
			facecolor="#9ca3af",
			edgecolor="none",
			alpha=0.40,
			zorder=zorder_front - 1.0,
		)
		ax.plot([p[0] for p in back_arc], [p[1] for p in back_arc], color="#6b7280", linewidth=1.4, zorder=zorder_front - 0.4)
		ax.plot(
			[front_arc[0][0], back_arc[0][0]],
			[front_arc[0][1], back_arc[0][1]],
			color="#6b7280",
			linewidth=1.2,
			zorder=zorder_front - 0.3,
		)
		ax.plot(
			[front_arc[-1][0], back_arc[-1][0]],
			[front_arc[-1][1], back_arc[-1][1]],
			color="#6b7280",
			linewidth=1.2,
			zorder=zorder_front - 0.3,
		)
	ax.plot([p[0] for p in front_arc], [p[1] for p in front_arc], color="#4b5563", linewidth=2.6, zorder=zorder_front)


def draw_linear_plate_with_thickness(
	ax: plt.Axes,
	elem: LinearElement,
	front_color: str,
	front_width: float,
	thickness_mm: float,
	zorder_front: float,
) -> None:
	a, b = elem.endpoints()
	if thickness_mm > EPS:
		n = elem.normal()
		back_a = v_sub(a, v_scale(n, thickness_mm))
		back_b = v_sub(b, v_scale(n, thickness_mm))
		poly = [a, b, back_b, back_a]
		ax.fill(
			[p[0] for p in poly],
			[p[1] for p in poly],
			facecolor="#94a3b8",
			edgecolor="none",
			alpha=0.35,
			zorder=zorder_front - 1.0,
		)
		ax.plot([back_a[0], back_b[0]], [back_a[1], back_b[1]], color="#475569", linewidth=max(1.0, front_width * 0.55), zorder=zorder_front - 0.4)
		ax.plot([a[0], back_a[0]], [a[1], back_a[1]], color="#475569", linewidth=1.0, zorder=zorder_front - 0.3)
		ax.plot([b[0], back_b[0]], [b[1], back_b[1]], color="#475569", linewidth=1.0, zorder=zorder_front - 0.3)
	ax.plot([a[0], b[0]], [a[1], b[1]], color=front_color, linewidth=front_width, zorder=zorder_front)


def setup_scene_axes(
	ax: plt.Axes,
	view_center: Tuple[float, float],
	view_size: Tuple[float, float],
	background_color: str = "#ffffff",
	show_axes_labels: bool = True,
) -> None:
	cx, cy = view_center
	vw, vh = view_size
	x_min = cx - vw / 2.0
	x_max = cx + vw / 2.0
	y_min = cy - vh / 2.0
	y_max = cy + vh / 2.0
	ax.set_xlim(x_min, x_max)
	ax.set_ylim(y_min, y_max)
	ax.set_aspect("equal", adjustable="box")
	ax.set_facecolor(background_color)
	ax.xaxis.set_major_locator(MultipleLocator(5.0))
	ax.xaxis.set_minor_locator(MultipleLocator(1.0))
	ax.yaxis.set_major_locator(MultipleLocator(5.0))
	ax.yaxis.set_minor_locator(MultipleLocator(1.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)
	ax.tick_params(which="major", labelsize=8, colors="#374151", length=4)
	ax.tick_params(which="minor", colors="#94a3b8", length=2)
	for spine in ax.spines.values():
		spine.set_color("#94a3b8")
		spine.set_linewidth(0.9)
	if show_axes_labels:
		ax.set_xlabel("Position (mm)", fontsize=9, color="#374151")
		ax.set_ylabel("Position (mm)", fontsize=9, color="#374151")
	else:
		ax.set_xlabel("")
		ax.set_ylabel("")


def add_axis_arrow(
	ax: plt.Axes,
	origin: Tuple[float, float],
	axis: Tuple[float, float],
	length_mm: float = 2.0,
	color: str = "#4b5563",
) -> None:
	axis_n = v_norm(axis)
	tip = v_add(origin, v_scale(axis_n, length_mm))
	ax.annotate(
		"",
		xy=tip,
		xytext=origin,
		arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.0, mutation_scale=8, shrinkA=0, shrinkB=0),
		zorder=6,
	)


def draw_detector_ruler(ax: plt.Axes, detector: LinearDetector) -> None:
	# Draw a compact ruler aligned to detector tangent with 1 mm minor and 5 mm major ticks.
	t = detector.tangent()
	n = detector.normal()
	u_min, u_max = detector.u_bounds()
	# Put ruler on the opposite side of the detector normal arrow.
	base_offset = -0.9
	minor_len = 0.45
	major_len = 0.85
	label_offset = 1.55
	start = int(ceil(u_min))
	end = int(floor(u_max))

	for tick_mm in range(start, end + 1):
		tick_u = float(tick_mm)
		if not detector.contains_u(tick_u):
			continue
		base_point = v_add(detector.position, v_add(v_scale(t, tick_u), v_scale(n, base_offset)))
		ruler_mm = detector.ruler_value_mm(tick_u)
		is_major = abs(ruler_mm - round(ruler_mm / 5.0) * 5.0) < 0.2
		tick_len = major_len if is_major else minor_len
		tip_point = v_add(base_point, v_scale(n, tick_len))
		ax.plot(
			[base_point[0], tip_point[0]],
			[base_point[1], tip_point[1]],
			color="#1f2937",
			linewidth=1.0 if is_major else 0.7,
			alpha=0.9,
			zorder=8,
		)
		if is_major:
			label_point = v_add(base_point, v_scale(n, label_offset))
			label_text = f"{int(round(ruler_mm))}"
			ax.text(
				label_point[0],
				label_point[1],
				label_text,
				fontsize=6.5,
				color="#111827",
				ha="center",
				va="center",
				rotation=degrees(atan2(t[1], t[0])),
				rotation_mode="anchor",
				zorder=9,
			)

	tail = v_add(detector.position, v_add(v_scale(t, u_min), v_scale(n, base_offset)))
	head = v_add(detector.position, v_add(v_scale(t, u_max), v_scale(n, base_offset)))
	ax.plot([tail[0], head[0]], [tail[1], head[1]], color="#334155", linewidth=0.7, alpha=0.65, zorder=7)
	# Explicitly mark ruler zero at the configured detector end.
	zero_u = u_max if DETECTOR_RULER_ZERO_AT_MAX_END else u_min
	zero_point = v_add(detector.position, v_add(v_scale(t, zero_u), v_scale(n, base_offset)))
	zero_tip = v_add(zero_point, v_scale(n, major_len + 0.25))
	ax.plot(
		[zero_point[0], zero_tip[0]],
		[zero_point[1], zero_tip[1]],
		color="#991b1b",
		linewidth=1.2,
		zorder=9,
	)
	ax.scatter([zero_tip[0]], [zero_tip[1]], s=14, color="#b91c1c", zorder=10)
	zero_label = v_add(zero_tip, v_scale(n, 0.45))
	ax.text(
		zero_label[0],
		zero_label[1],
		"0",
		fontsize=7.2,
		color="#991b1b",
		ha="center",
		va="center",
		rotation=degrees(atan2(t[1], t[0])),
		rotation_mode="anchor",
		zorder=10,
	)
	label_anchor = v_add(detector.position, v_scale(n, base_offset + label_offset + 0.55))
	ax.text(
		label_anchor[0],
		label_anchor[1],
		"Detector ruler (mm)",
		fontsize=6.8,
		color="#334155",
		ha="center",
		va="center",
		rotation=degrees(atan2(t[1], t[0])),
		rotation_mode="anchor",
		zorder=9,
	)


def draw_scene_matplotlib(
	filepath: str,
	sources: Sequence[RaySource],
	elements: Sequence[OpticalElement],
	rays: Sequence[Ray],
	focal_points: Optional[Sequence[Tuple[float, float, float]]] = None,
	view_center: Tuple[float, float] = (0.0, 0.0),
	view_size: Tuple[float, float] = (320.0, 220.0),
	canvas_size: Tuple[int, int] = (1280, 800),
	title: str = "Ray Trace",
	monochrome: bool = False,
	show_labels: bool = False,
	layout: Optional[Dict[str, float]] = None,
) -> None:
	fig_w = max(7.0, canvas_size[0] / 180.0)
	fig_h = max(5.0, canvas_size[1] / 180.0)
	fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
	bg_color = "#ffffff" if monochrome else RAYTRACE_BACKGROUND_COLOR
	fig.patch.set_facecolor(bg_color)
	setup_scene_axes(ax, view_center, view_size, background_color=bg_color, show_axes_labels=show_labels)
	ax.set_title(title, fontsize=12, color="#111827", pad=10)

	# Build a coarse overlap map so places with many wavelengths co-propagating render as mixed white.
	seg_overlap: Dict[Tuple[int, int], Dict[str, float]] = {}
	for ray in rays:
		if len(ray.path) < 2:
			continue
		for i in range(len(ray.path) - 1):
			p0 = ray.path[i]
			p1 = ray.path[i + 1]
			mid = (0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]))
			key = (
				int(round(mid[0] / max(EPS, OVERLAP_MIX_BIN_MM))),
				int(round(mid[1] / max(EPS, OVERLAP_MIX_BIN_MM))),
			)
			entry = seg_overlap.get(key)
			if entry is None:
				seg_overlap[key] = {
					"count": 1.0,
					"wl_min": ray.wavelength_nm,
					"wl_max": ray.wavelength_nm,
				}
			else:
				entry["count"] += 1.0
				entry["wl_min"] = min(entry["wl_min"], ray.wavelength_nm)
				entry["wl_max"] = max(entry["wl_max"], ray.wavelength_nm)

	for ray in rays:
		if len(ray.path) < 2:
			continue
		for i in range(len(ray.path) - 1):
			seg = (ray.path[i], ray.path[i + 1])
			if monochrome:
				color = "#4b5563"
				alpha = 0.42
			else:
				color = color_for_wavelength(ray.wavelength_nm)
				alpha = max(0.06, min(0.22, 0.05 + 0.12 * ray.intensity))
				mid = (0.5 * (seg[0][0] + seg[1][0]), 0.5 * (seg[0][1] + seg[1][1]))
				key = (
					int(round(mid[0] / max(EPS, OVERLAP_MIX_BIN_MM))),
					int(round(mid[1] / max(EPS, OVERLAP_MIX_BIN_MM))),
				)
				overlap_entry = seg_overlap.get(key)
				if overlap_entry is not None:
					overlap_count = int(overlap_entry["count"])
					wl_span = overlap_entry["wl_max"] - overlap_entry["wl_min"]
					if overlap_count >= OVERLAP_MIX_MIN_COUNT and wl_span >= OVERLAP_MIX_MIN_WL_SPAN_NM:
						# Broadband overlap appears mixed/white rather than monochromatic.
						color = "#f8fafc"
						alpha = max(alpha, 0.36)
				if (
					ray.first_dispersion_path_index is not None
					and (i + 1) <= ray.first_dispersion_path_index
				):
					# Before the grating split, the full spectrum is co-propagating and should appear white.
					color = "#f8fafc"
					alpha = max(alpha, 0.38)
			ax.plot(
				[seg[0][0], seg[1][0]],
				[seg[0][1], seg[1][1]],
				color=color,
				linewidth=1.25,
				alpha=alpha,
				zorder=2,
			)

	for elem in elements:
		if isinstance(elem, ConcaveMirror):
			draw_concave_mirror_with_thickness(ax, elem, zorder_front=4.0)
			add_axis_arrow(ax, elem.position, elem.axis(), color="#4b5563")
		elif isinstance(elem, LinearElement):
			if isinstance(elem, DiffractionGrating):
				color = "#0f766e"
				width = 2.8
				thickness_mm = GRATING_THICKNESS_MM
			elif isinstance(elem, LinearDetector):
				color = "#111827"
				width = 3.0
				thickness_mm = 0.0
			else:
				color = "#374151"
				width = 2.0
				thickness_mm = 0.0
			draw_linear_plate_with_thickness(ax, elem, color, width, thickness_mm, zorder_front=5.0)
			if isinstance(elem, LinearDetector):
				draw_detector_ruler(ax, elem)
			add_axis_arrow(ax, elem.position, elem.normal(), color="#4b5563")

	for src in sources:
		ax.scatter([src.position[0]], [src.position[1]], s=28, color="#b91c1c", zorder=6)
		add_axis_arrow(ax, src.position, angle_to_dir(src.rotation_deg), color="#7f1d1d")

	if (not monochrome) and focal_points:
		fx = [p[1] for p in focal_points]
		fy = [p[2] for p in focal_points]
		fc = [wavelength_to_rgba(p[0], alpha=0.96) for p in focal_points]
		ax.scatter(
			fx,
			fy,
			s=38,
			c=fc,
			marker="X",
			edgecolors="#111827",
			linewidths=0.35,
			zorder=8,
			label="Fitted focal points",
		)
		ax.legend(frameon=False, fontsize=8, loc="upper left")

	if show_labels and layout is not None:
		m1 = next((e for e in elements if isinstance(e, ConcaveMirror) and e.id == "M1"), None)
		g1 = next((e for e in elements if isinstance(e, DiffractionGrating) and e.id == "G1"), None)
		m2 = next((e for e in elements if isinstance(e, ConcaveMirror) and e.id == "M2"), None)
		d1 = next((e for e in elements if isinstance(e, LinearDetector) and e.id == "DET1"), None)

		def label_at(point: Tuple[float, float], text: str, dx: float = 1.5, dy: float = 1.5, color: str = "#111827") -> None:
			ax.text(point[0] + dx, point[1] + dy, text, fontsize=9, color=color, zorder=7)

		if sources and m1 is not None:
			mid = ((sources[0].position[0] + m1.position[0]) * 0.5, (sources[0].position[1] + m1.position[1]) * 0.5)
			label_at(mid, f"L_sc={layout['l_sc']:.3f} mm", dy=2.2, color="#374151")
		if m1 is not None and g1 is not None:
			mid = ((m1.position[0] + g1.position[0]) * 0.5, (m1.position[1] + g1.position[1]) * 0.5)
			label_at(mid, f"L_cg={layout['l_cg']:.3f} mm", dy=2.2, color="#374151")
			label_at(g1.position, f"alpha={layout['alpha_deg']:.3f} deg", dx=2.0, dy=-2.2, color="#111827")
		if g1 is not None and m2 is not None:
			mid = ((g1.position[0] + m2.position[0]) * 0.5, (g1.position[1] + m2.position[1]) * 0.5)
			label_at(mid, f"L_gf={layout['l_gf']:.3f} mm", dy=2.2, color="#374151")
			label_at(m2.position, f"theta_f={layout['theta_f']:.3f} deg", dx=2.0, dy=-2.2, color="#111827")
		if m2 is not None and d1 is not None:
			mid = ((m2.position[0] + d1.position[0]) * 0.5, (m2.position[1] + d1.position[1]) * 0.5)
			label_at(mid, f"L_fd={layout['l_fd']:.3f} mm", dy=2.2, color="#374151")
			# Place detector text on the opposite side of the detector to avoid overlap.
			d_text = v_sub(d1.position, v_scale(d1.normal(), 3.0))
			ax.text(d_text[0], d_text[1], f"theta_d={layout['theta_d']:.3f} deg", fontsize=9, color="#111827", zorder=7)
		ax.text(0.02, 0.98, "Annotated Spectrometer Configuration", transform=ax.transAxes, ha="left", va="top", fontsize=12, color="#111827")
		ax.text(
			0.02,
			0.94,
			f"theta_c={layout['theta_c']:.3f} deg, alpha={layout['alpha_deg']:.3f} deg, theta_f={layout['theta_f']:.3f} deg, theta_d={layout['theta_d']:.3f} deg",
			transform=ax.transAxes,
			ha="left",
			va="top",
			fontsize=9,
			color="#374151",
		)

	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def plot_configuration_diagram(
	filepath: str,
	sources: Sequence[RaySource],
	elements: Sequence[OpticalElement],
	layout: Dict[str, float],
	view_center: Tuple[float, float],
	view_size: Tuple[float, float],
	canvas_size: Tuple[int, int],
) -> None:
	fig_w = max(7.0, canvas_size[0] / 180.0)
	fig_h = max(5.0, canvas_size[1] / 180.0)
	fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
	fig.patch.set_facecolor("#ffffff")
	setup_scene_axes(ax, view_center, view_size, show_axes_labels=True)
	ax.set_title("Spectrometer Configuration", fontsize=12, color="#111827", pad=10)

	m1 = next((e for e in elements if isinstance(e, ConcaveMirror) and e.id == "M1"), None)
	g1 = next((e for e in elements if isinstance(e, DiffractionGrating) and e.id == "G1"), None)
	m2 = next((e for e in elements if isinstance(e, ConcaveMirror) and e.id == "M2"), None)
	d1 = next((e for e in elements if isinstance(e, LinearDetector) and e.id == "DET1"), None)
	if not sources or m1 is None or g1 is None or m2 is None or d1 is None:
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	def draw_element_outline(elem: OpticalElement) -> None:
		if isinstance(elem, ConcaveMirror):
			draw_concave_mirror_with_thickness(ax, elem, zorder_front=4.0)
		elif isinstance(elem, LinearElement):
			if isinstance(elem, DiffractionGrating):
				color = "#0f766e"
				width = 2.6
				thickness_mm = GRATING_THICKNESS_MM
			elif isinstance(elem, LinearDetector):
				color = "#111827"
				width = 2.8
				thickness_mm = 0.0
			else:
				color = "#374151"
				width = 2.0
				thickness_mm = 0.0
			draw_linear_plate_with_thickness(ax, elem, color, width, thickness_mm, zorder_front=4.0)

	for elem in elements:
		draw_element_outline(elem)

	src = sources[0]
	centers = [src.position, m1.position, g1.position, m2.position, d1.position]
	for p in centers:
		ax.scatter([p[0]], [p[1]], s=18, color="#1f2937", zorder=6)

	segments = [
		(src.position, m1.position, "sc", 0.55, -2.6, (0.2, -0.6)),
		(m1.position, g1.position, "cg", 0.45, 4.0, (1.2, 0.0)),
		(g1.position, m2.position, "gf", 0.56, 3.0, (-1.0, 1.0)),
		(m2.position, d1.position, "fd", 0.38, -7.2, (-2.2, -2.2)),
	]
	for a, b, name, along_t, offset, nudge in segments:
		ax.plot([a[0], b[0]], [a[1], b[1]], color="#475569", linewidth=1.25, linestyle=":", zorder=2)
		mid = (a[0] + along_t * (b[0] - a[0]), a[1] + along_t * (b[1] - a[1]))
		dir_n = v_norm(v_sub(b, a))
		perp = v_perp(dir_n)
		label_pos = v_add(mid, v_scale(perp, offset))
		nx, ny = nudge
		label_pos = (label_pos[0] + nx, label_pos[1] + ny)
		dist = v_len(v_sub(b, a))
		ax.text(
			label_pos[0],
			label_pos[1],
			rf"$l_{{{name}}}={dist:.3f}\,\mathrm{{mm}}$",
			fontsize=8.1,
			color="#334155",
			zorder=7,
			bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.76),
		)

	def draw_normal(center: Tuple[float, float], normal: Tuple[float, float], label: str, dx: float = 0.4, dy: float = 0.4) -> None:
		nn = v_norm(normal)
		p = v_add(center, v_scale(nn, 8.0))
		ax.plot([center[0], p[0]], [center[1], p[1]], color="#2563eb", linewidth=1.4, linestyle="--", zorder=5)
		ax.text(p[0] + dx, p[1] + dy, label, fontsize=8, color="#1d4ed8", zorder=8)

	draw_normal(m1.position, m1.axis(), r"$n_{M1}$", dx=0.6, dy=1.2)
	draw_normal(g1.position, g1.normal(), r"$n_{G1}$", dx=0.4, dy=-1.0)
	draw_normal(m2.position, m2.axis(), r"$n_{M2}$", dx=0.6, dy=0.2)
	draw_normal(d1.position, d1.normal(), r"$n_{D}$", dx=-3.2, dy=-0.8)

	def draw_angle(
		center: Tuple[float, float],
		v_ref: Tuple[float, float],
		v_line: Tuple[float, float],
		radius: float,
		text: str,
		text_offset: Tuple[float, float] = (0.0, 0.0),
	) -> None:
		a1 = degrees(atan2(v_ref[1], v_ref[0]))
		a2 = degrees(atan2(v_line[1], v_line[0]))
		delta = (a2 - a1) % 360.0
		if delta > 180.0:
			a1, a2 = a2, a1
		arc = Arc(center, 2.0 * radius, 2.0 * radius, angle=0.0, theta1=a1, theta2=a2, color="#b45309", linewidth=1.5, zorder=6)
		ax.add_patch(arc)
		am = radians(0.5 * (a1 + a2))
		lp = (center[0] + (radius + 1.1) * cos(am), center[1] + (radius + 1.1) * sin(am))
		ax.text(lp[0] + text_offset[0], lp[1] + text_offset[1], text, fontsize=8.3, color="#92400e", zorder=8)

	v_sc = v_sub(src.position, m1.position)
	v_cg = v_sub(m1.position, g1.position)
	v_gf = v_sub(g1.position, m2.position)
	v_fd = v_sub(m2.position, d1.position)
	draw_angle(m1.position, m1.axis(), v_sc, 4.1, rf"$\theta_c={layout['theta_c']:.3f}^\circ$", text_offset=(1.0, 0.7))
	draw_angle(g1.position, g1.normal(), v_cg, 3.5, rf"$\alpha={layout['alpha_deg']:.3f}^\circ$", text_offset=(-1.5, 2.5))
	draw_angle(m2.position, m2.axis(), v_gf, 4.0, rf"$\theta_f={layout['theta_f']:.3f}^\circ$", text_offset=(0.3, 0.4))
	draw_angle(d1.position, d1.normal(), v_fd, 3.4, rf"$\theta_d={layout['theta_d']:.3f}^\circ$", text_offset=(-2.0, -0.6))

	# Highlight the actual exposed detector span from strongest wavelength-hit positions.
	exposed_rows = strongest_position_per_wavelength(d1)
	if len(exposed_rows) >= 2:
		u_vals = [r[1] for r in exposed_rows]
		u_a = min(u_vals)
		u_b = max(u_vals)
		span_mm = u_b - u_a
		td = d1.tangent()
		p_a = v_add(d1.position, v_scale(td, u_a))
		p_b = v_add(d1.position, v_scale(td, u_b))
		ax.plot([p_a[0], p_b[0]], [p_a[1], p_b[1]], color="#be123c", linewidth=3.0, alpha=0.9, zorder=9)
		mid = (0.5 * (p_a[0] + p_b[0]), 0.5 * (p_a[1] + p_b[1]))
		n_off = v_scale(d1.normal(), -1.6)
		lp = v_add(mid, n_off)
		ax.text(
			lp[0],
			lp[1],
			f"exposed span = {span_mm:.3f} mm",
			fontsize=8.0,
			color="#9f1239",
			ha="center",
			va="center",
			rotation=degrees(atan2(td[1], td[0])),
			rotation_mode="anchor",
			bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#f9a8d4", alpha=0.9),
			zorder=10,
		)

	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def world_to_canvas(
	point: Tuple[float, float],
	view_center: Tuple[float, float],
	view_size: Tuple[float, float],
	canvas_size: Tuple[int, int],
) -> Tuple[float, float]:
	x, y = point
	cx, cy = view_center
	vw, vh = view_size
	cw, ch = canvas_size
	nx = (x - (cx - vw / 2.0)) / vw
	ny = (y - (cy - vh / 2.0)) / vh
	return (nx * cw, (1.0 - ny) * ch)


def write_svg(
	filepath: str,
	sources: Sequence[RaySource],
	elements: Sequence[OpticalElement],
	rays: Sequence[Ray],
	view_center: Tuple[float, float] = (0.0, 0.0),
	view_size: Tuple[float, float] = (320.0, 220.0),
	canvas_size: Tuple[int, int] = (1280, 800),
) -> None:
	cw, ch = canvas_size
	lines: List[str] = []
	arrow_len_mm = 2.0
	arrow_head_mm = 0.7
	lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">')
	lines.append('<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>')
	tau = 2.0 * 3.141592653589793

	def add_axis_arrow(start: Tuple[float, float], axis: Tuple[float, float], color: str = "#4b5563") -> None:
		axis_n = v_norm(axis)
		tip = v_add(start, v_scale(axis_n, arrow_len_mm))
		base_center = v_sub(tip, v_scale(axis_n, arrow_head_mm))
		perp = v_perp(axis_n)
		head_half_width = arrow_head_mm * 0.45
		head_left = v_add(base_center, v_scale(perp, head_half_width))
		head_right = v_sub(base_center, v_scale(perp, head_half_width))

		sx, sy = world_to_canvas(start, view_center, view_size, canvas_size)
		tx, ty = world_to_canvas(tip, view_center, view_size, canvas_size)
		lx, ly = world_to_canvas(head_left, view_center, view_size, canvas_size)
		rx, ry = world_to_canvas(head_right, view_center, view_size, canvas_size)
		lines.append(
			f'<line x1="{sx:.2f}" y1="{sy:.2f}" x2="{tx:.2f}" y2="{ty:.2f}" stroke="{color}" stroke-width="1.1"/>'
		)
		lines.append(
			f'<polygon points="{tx:.2f},{ty:.2f} {lx:.2f},{ly:.2f} {rx:.2f},{ry:.2f}" fill="{color}"/>'
		)

	def canvas_angle(point: Tuple[float, float], center: Tuple[float, float]) -> float:
		return (atan2(point[1] - center[1], point[0] - center[0]) + tau) % tau

	def angle_between_clockwise(start: float, target: float, end: float) -> bool:
		span = (end - start) % tau
		delta = (target - start) % tau
		return delta <= span

	def concave_mirror_arc(element: ConcaveMirror) -> str:
		start_world, end_world = element.endpoints()
		center_world = element.center()
		start = world_to_canvas(start_world, view_center, view_size, canvas_size)
		end = world_to_canvas(end_world, view_center, view_size, canvas_size)
		center = world_to_canvas(center_world, view_center, view_size, canvas_size)
		vertex = world_to_canvas(element.position, view_center, view_size, canvas_size)

		radius = v_len(v_sub(start, center))
		start_angle = canvas_angle(start, center)
		vertex_angle = canvas_angle(vertex, center)
		end_angle = canvas_angle(end, center)
		sweep_flag = 1 if angle_between_clockwise(start_angle, vertex_angle, end_angle) else 0
		return (
			f'M {start[0]:.2f} {start[1]:.2f} '
			f'A {radius:.2f} {radius:.2f} 0 0 {sweep_flag} {end[0]:.2f} {end[1]:.2f}'
		)

	# Draw metric grid: 10 mm major cells with 5 mm subdivisions.
	cx, cy = view_center
	vw, vh = view_size
	x_min = cx - vw / 2.0
	x_max = cx + vw / 2.0
	y_min = cy - vh / 2.0
	y_max = cy + vh / 2.0

	x_minor_start = int(floor(x_min / 5.0))
	x_minor_end = int(ceil(x_max / 5.0))
	for i in range(x_minor_start, x_minor_end + 1):
		x = i * 5.0
		x1, y1 = world_to_canvas((x, y_min), view_center, view_size, canvas_size)
		x2, y2 = world_to_canvas((x, y_max), view_center, view_size, canvas_size)
		major = (i % 2) == 0
		stroke = "#d1d5db" if major else "#eceff3"
		width = "0.8" if major else "0.5"
		lines.append(
			f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
			f'stroke="{stroke}" stroke-width="{width}"/>'
		)

	y_minor_start = int(floor(y_min / 5.0))
	y_minor_end = int(ceil(y_max / 5.0))
	for i in range(y_minor_start, y_minor_end + 1):
		y = i * 5.0
		x1, y1 = world_to_canvas((x_min, y), view_center, view_size, canvas_size)
		x2, y2 = world_to_canvas((x_max, y), view_center, view_size, canvas_size)
		major = (i % 2) == 0
		stroke = "#d1d5db" if major else "#eceff3"
		width = "0.8" if major else "0.7"
		lines.append(
			f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
			f'stroke="{stroke}" stroke-width="{width}"/>'
		)

	# Outline of the rendered world area.
	lines.append(
		f'<rect x="0" y="0" width="{cw}" height="{ch}" fill="none" stroke="#9ca3af" stroke-width="1.2"/>'
	)

	for ray in rays:
		if len(ray.path) < 2:
			continue
		pts = [world_to_canvas(p, view_center, view_size, canvas_size) for p in ray.path]
		path_data = " ".join((f"L {x:.2f} {y:.2f}" if i else f"M {x:.2f} {y:.2f}") for i, (x, y) in enumerate(pts))
		color = color_for_wavelength(ray.wavelength_nm)
		alpha = max(0.04, min(0.18, 0.04 + 0.12 * ray.intensity))
		lines.append(
			f'<path d="{path_data}" stroke="{color}" stroke-opacity="{alpha:.3f}" stroke-width="1.6" fill="none"/>'
		)

	for elem in elements:
		if isinstance(elem, LinearElement):
			a, b = elem.endpoints()
			ax, ay = world_to_canvas(a, view_center, view_size, canvas_size)
			bx, by = world_to_canvas(b, view_center, view_size, canvas_size)
			if isinstance(elem, DiffractionGrating):
				color = "#0f766e"
				width = 3.0
			elif isinstance(elem, LinearDetector):
				color = "#111827"
				width = 3.5
			else:
				color = "#374151"
				width = 2.0
			lines.append(
				f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{bx:.2f}" y2="{by:.2f}" stroke="{color}" stroke-width="{width}"/>'
			)
			# Linear-element optical axis is normal to the element line.
			add_axis_arrow(elem.position, elem.normal(), color="#4b5563")
		elif isinstance(elem, ConcaveMirror):
			lines.append(
				f'<path d="{concave_mirror_arc(elem)}" stroke="#6b7280" stroke-width="3.0" fill="none"/>'
			)
			# Mirror optical axis points toward focal point from the vertex.
			add_axis_arrow(elem.position, elem.axis(), color="#4b5563")

	for src in sources:
		sx, sy = world_to_canvas(src.position, view_center, view_size, canvas_size)
		lines.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="4" fill="#b91c1c"/>')
		# Source optical axis follows source rotation direction.
		add_axis_arrow(src.position, angle_to_dir(src.rotation_deg), color="#7f1d1d")

	lines.append("</svg>")
	with open(filepath, "w", encoding="utf-8") as f:
		f.write("\n".join(lines))


def write_monochrome_svg(
	filepath: str,
	sources: Sequence[RaySource],
	elements: Sequence[OpticalElement],
	rays: Sequence[Ray],
	view_center: Tuple[float, float] = (0.0, 0.0),
	view_size: Tuple[float, float] = (320.0, 220.0),
	canvas_size: Tuple[int, int] = (1280, 800),
) -> None:
	cw, ch = canvas_size
	lines: List[str] = []
	lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">')
	lines.append('<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>')
	tau = 2.0 * 3.141592653589793

	def add_axis_arrow(start: Tuple[float, float], axis: Tuple[float, float], color: str = "#4b5563") -> None:
		arrow_len_mm = 2.0
		arrow_head_mm = 0.7
		axis_n = v_norm(axis)
		tip = v_add(start, v_scale(axis_n, arrow_len_mm))
		base_center = v_sub(tip, v_scale(axis_n, arrow_head_mm))
		perp = v_perp(axis_n)
		head_half_width = arrow_head_mm * 0.45
		head_left = v_add(base_center, v_scale(perp, head_half_width))
		head_right = v_sub(base_center, v_scale(perp, head_half_width))

		sx, sy = world_to_canvas(start, view_center, view_size, canvas_size)
		tx, ty = world_to_canvas(tip, view_center, view_size, canvas_size)
		lx, ly = world_to_canvas(head_left, view_center, view_size, canvas_size)
		rx, ry = world_to_canvas(head_right, view_center, view_size, canvas_size)
		lines.append(f'<line x1="{sx:.2f}" y1="{sy:.2f}" x2="{tx:.2f}" y2="{ty:.2f}" stroke="{color}" stroke-width="1.1"/>')
		lines.append(f'<polygon points="{tx:.2f},{ty:.2f} {lx:.2f},{ly:.2f} {rx:.2f},{ry:.2f}" fill="{color}"/>')

	def concave_mirror_arc(element: ConcaveMirror) -> str:
		start_world, end_world = element.endpoints()
		center_world = element.center()
		start = world_to_canvas(start_world, view_center, view_size, canvas_size)
		end = world_to_canvas(end_world, view_center, view_size, canvas_size)
		center = world_to_canvas(center_world, view_center, view_size, canvas_size)
		vertex = world_to_canvas(element.position, view_center, view_size, canvas_size)
		radius = v_len(v_sub(start, center))
		start_angle = (atan2(start[1] - center[1], start[0] - center[0]) + tau) % tau
		vertex_angle = (atan2(vertex[1] - center[1], vertex[0] - center[0]) + tau) % tau
		end_angle = (atan2(end[1] - center[1], end[0] - center[0]) + tau) % tau
		span = (end_angle - start_angle) % tau
		delta = (vertex_angle - start_angle) % tau
		sweep_flag = 1 if delta <= span else 0
		return f'M {start[0]:.2f} {start[1]:.2f} A {radius:.2f} {radius:.2f} 0 0 {sweep_flag} {end[0]:.2f} {end[1]:.2f}'

	for ray in rays:
		if len(ray.path) < 2:
			continue
		pts = [world_to_canvas(p, view_center, view_size, canvas_size) for p in ray.path]
		path_data = " ".join((f"L {x:.2f} {y:.2f}" if i else f"M {x:.2f} {y:.2f}") for i, (x, y) in enumerate(pts))
		lines.append(f'<path d="{path_data}" stroke="#4b5563" stroke-opacity="0.45" stroke-width="1.2" fill="none"/>')

	for elem in elements:
		if isinstance(elem, LinearElement):
			a, b = elem.endpoints()
			ax, ay = world_to_canvas(a, view_center, view_size, canvas_size)
			bx, by = world_to_canvas(b, view_center, view_size, canvas_size)
			if isinstance(elem, DiffractionGrating):
				color = "#0f766e"
				width = 3.0
			elif isinstance(elem, LinearDetector):
				color = "#111827"
				width = 3.5
			else:
				color = "#374151"
				width = 2.0
			lines.append(
				f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{bx:.2f}" y2="{by:.2f}" stroke="{color}" stroke-width="{width}"/>'
			)
			add_axis_arrow(elem.position, elem.normal(), color="#4b5563")
		elif isinstance(elem, ConcaveMirror):
			lines.append(f'<path d="{concave_mirror_arc(elem)}" stroke="#6b7280" stroke-width="3.0" fill="none"/>')
			add_axis_arrow(elem.position, elem.axis(), color="#4b5563")

	for src in sources:
		sx, sy = world_to_canvas(src.position, view_center, view_size, canvas_size)
		lines.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="4" fill="#111827"/>')

	lines.append("</svg>")
	with open(filepath, "w", encoding="utf-8") as f:
		f.write("\n".join(lines))


def print_source_spectrum(sources: Sequence[RaySource]) -> None:
	print("Source Spectrum")
	print("=" * 72)
	for src in sources:
		if isinstance(src, MultiSpectralSource):
			curve = SpectrumCurve.from_csv(src.spectrum_csv, src.spectrum_x_key, src.spectrum_y_key)
			print(f"[{src.id}] {len(curve.points)} spectral bins from {src.spectrum_csv}")
			for wl, inten in curve.points:
				print(f"  lambda={wl:7.2f} nm | relative_intensity={inten:.4f}")
		else:
			print(f"[{src.id}] lambda={getattr(src, 'wavelength_nm', float('nan')):7.2f} nm")
	print()


def plot_source_spectrum(filepath: str, spectrum_csv: str) -> None:
	curve = SpectrumCurve.from_csv(spectrum_csv, "wavelength_nm", "intensity")
	x_min = curve.points[0][0]
	x_max = curve.points[-1][0]
	sample_count = 2200
	xs = [x_min + i * (x_max - x_min) / (sample_count - 1) for i in range(sample_count)]
	ys = [curve.value(x) for x in xs]
	fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
	for i in range(len(xs) - 1):
		x0 = xs[i]
		x1 = xs[i + 1]
		y0 = ys[i]
		y1 = ys[i + 1]
		wl_mid = 0.5 * (x0 + x1)
		ax.fill_between([x0, x1], [y0, y1], [0.0, 0.0], color=wavelength_to_rgba(wl_mid, alpha=0.30), linewidth=0.0, zorder=1)
	ax.plot(xs, ys, color="#1d4ed8", linewidth=1.8, zorder=3)
	ax.xaxis.set_major_locator(MultipleLocator(50.0))
	ax.xaxis.set_minor_locator(MultipleLocator(10.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)
	ax.set_title("Source Spectrum")
	ax.set_xlabel("Wavelength (nm)")
	ax.set_ylabel("Relative intensity")
	ax.set_xlim(x_min, x_max)
	ax.set_ylim(0.0, max(ys) * 1.1)
	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def write_configuration_svg(
	filepath: str,
	sources: Sequence[RaySource],
	elements: Sequence[OpticalElement],
	layout: Dict[str, float],
	view_center: Tuple[float, float],
	view_size: Tuple[float, float],
	canvas_size: Tuple[int, int],
) -> None:
	lines: List[str] = []
	cw, ch = canvas_size
	lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">')
	lines.append('<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>')

	def p2c(p: Tuple[float, float]) -> Tuple[float, float]:
		return world_to_canvas(p, view_center, view_size, canvas_size)

	def draw_normal(origin: Tuple[float, float], normal: Tuple[float, float], label: str) -> None:
		end = v_add(origin, v_scale(v_norm(normal), 8.0))
		sx, sy = p2c(origin)
		ex, ey = p2c(end)
		lines.append(f'<line x1="{sx:.2f}" y1="{sy:.2f}" x2="{ex:.2f}" y2="{ey:.2f}" stroke="#6b7280" stroke-width="1.3"/>')
		lines.append(f'<text x="{ex + 4:.2f}" y="{ey - 4:.2f}" font-size="12" fill="#374151">{label}</text>')

	def draw_distance(a: Tuple[float, float], b: Tuple[float, float], label: str, dy: float = -8.0) -> None:
		ax, ay = p2c(a)
		bx, by = p2c(b)
		mx = 0.5 * (ax + bx)
		my = 0.5 * (ay + by)
		lines.append(f'<line x1="{ax:.2f}" y1="{ay:.2f}" x2="{bx:.2f}" y2="{by:.2f}" stroke="#9ca3af" stroke-width="1.0" stroke-dasharray="5 3"/>')
		lines.append(f'<text x="{mx + 4:.2f}" y="{my + dy:.2f}" font-size="12" fill="#111827">{label}</text>')

	for elem in elements:
		if isinstance(elem, ConcaveMirror):
			start, end = elem.endpoints()
			sx, sy = p2c(start)
			ex, ey = p2c(end)
			lines.append(f'<line x1="{sx:.2f}" y1="{sy:.2f}" x2="{ex:.2f}" y2="{ey:.2f}" stroke="#4b5563" stroke-width="2.6"/>')
			draw_normal(elem.position, elem.axis(), f"{elem.id} n")
		elif isinstance(elem, LinearElement):
			start, end = elem.endpoints()
			sx, sy = p2c(start)
			ex, ey = p2c(end)
			color = "#0f766e" if isinstance(elem, DiffractionGrating) else "#111827"
			lines.append(f'<line x1="{sx:.2f}" y1="{sy:.2f}" x2="{ex:.2f}" y2="{ey:.2f}" stroke="{color}" stroke-width="2.2"/>')
			draw_normal(elem.position, elem.normal(), f"{elem.id} n")

	for src in sources:
		sx, sy = p2c(src.position)
		lines.append(f'<circle cx="{sx:.2f}" cy="{sy:.2f}" r="3.5" fill="#b91c1c"/>')
		lines.append(f'<text x="{sx + 6:.2f}" y="{sy - 6:.2f}" font-size="12" fill="#7f1d1d">{src.id}</text>')

	m1 = next((e for e in elements if isinstance(e, ConcaveMirror) and e.id == "M1"), None)
	g1 = next((e for e in elements if isinstance(e, DiffractionGrating) and e.id == "G1"), None)
	m2 = next((e for e in elements if isinstance(e, ConcaveMirror) and e.id == "M2"), None)
	d1 = next((e for e in elements if isinstance(e, LinearDetector) and e.id == "DET1"), None)
	if sources and m1 is not None:
		draw_distance(sources[0].position, m1.position, f"L_sc={layout['l_sc']:.3f} mm")
	if m1 is not None and g1 is not None:
		draw_distance(m1.position, g1.position, f"L_cg={layout['l_cg']:.3f} mm")
		gx, gy = p2c(g1.position)
		lines.append(f'<text x="{gx + 8:.2f}" y="{gy - 22:.2f}" font-size="12" fill="#111827">alpha={layout["alpha_deg"]:.3f} deg</text>')
	if g1 is not None and m2 is not None:
		draw_distance(g1.position, m2.position, f"L_gf={layout['l_gf']:.3f} mm")
		mx, my = p2c(m2.position)
		lines.append(f'<text x="{mx + 8:.2f}" y="{my - 22:.2f}" font-size="12" fill="#111827">theta_f={layout["theta_f"]:.3f} deg</text>')
	if m2 is not None and d1 is not None:
		draw_distance(m2.position, d1.position, f"L_fd={layout['l_fd']:.3f} mm")
		dx, dy = p2c(d1.position)
		lines.append(f'<text x="{dx - 82:.2f}" y="{dy + 10:.2f}" font-size="12" fill="#111827">theta_d={layout["theta_d"]:.3f} deg</text>')

	lines.append('<text x="18" y="24" font-size="14" fill="#111827">Annotated Spectrometer Configuration</text>')
	lines.append(f'<text x="18" y="44" font-size="12" fill="#374151">theta_c={layout["theta_c"]:.3f}°, alpha={layout["alpha_deg"]:.3f}°, theta_f={layout["theta_f"]:.3f}°, theta_d={layout["theta_d"]:.3f}°</text>')
	lines.append("</svg>")
	with open(filepath, "w", encoding="utf-8") as f:
		f.write("\n".join(lines))


def write_detector_plot_svg(filepath: str, detector: LinearDetector, canvas_size: Tuple[int, int] = (1000, 520)) -> None:
	cw, ch = canvas_size
	margin_left = 70
	margin_right = 25
	margin_top = 25
	margin_bottom = 60
	plot_w = cw - margin_left - margin_right
	plot_h = ch - margin_top - margin_bottom

	if not detector.hits:
		with open(filepath, "w", encoding="utf-8") as f:
			f.write('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="200"><text x="24" y="64" font-size="20">No detector hits</text></svg>')
		return

	x_min = -detector.width_mm / 2.0
	x_max = detector.width_mm / 2.0
	x_span = max(EPS, x_max - x_min)
	sigma = max(0.25, detector.width_mm / 120.0)
	sample_count = 300
	samples = [x_min + i * x_span / (sample_count - 1) for i in range(sample_count)]
	y_values: List[float] = []
	for x in samples:
		value = 0.0
		for hit in detector.hits:
			dx = x - hit["position_mm"]
			value += hit["intensity"] * exp(-0.5 * (dx / sigma) ** 2)
		y_values.append(value)
	y_max = max(y_values)
	y_min = 0.0
	y_span = max(EPS, y_max - y_min)

	def map_x(x: float) -> float:
		return margin_left + ((x - x_min) / x_span) * plot_w

	def map_y(y: float) -> float:
		return margin_top + (1.0 - (y - y_min) / y_span) * plot_h

	poly = " ".join(f"{map_x(x):.2f},{map_y(y):.2f}" for x, y in zip(samples, y_values))

	lines = [
		f'<svg xmlns="http://www.w3.org/2000/svg" width="{cw}" height="{ch}" viewBox="0 0 {cw} {ch}">',
		'<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
		f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#111827" stroke-width="1.3"/>',
		f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#111827" stroke-width="1.3"/>',
		f'<polyline points="{poly}" fill="none" stroke="#2563eb" stroke-width="2.0"/>',
		f'<text x="{cw / 2 - 120:.2f}" y="22" font-size="14" fill="#111827">Detector Intensity vs Position</text>',
		f'<text x="{cw / 2 - 45:.2f}" y="{ch - 16}" font-size="12" fill="#374151">Position (mm)</text>',
		f'<text x="12" y="{margin_top + 10}" font-size="12" fill="#374151">Intensity</text>',
		f'<text x="{margin_left - 8}" y="{margin_top + plot_h + 18}" font-size="11" fill="#6b7280" text-anchor="end">{x_min:.2f}</text>',
		f'<text x="{margin_left + plot_w + 8}" y="{margin_top + plot_h + 18}" font-size="11" fill="#6b7280">{x_max:.2f}</text>',
		f'<text x="{margin_left - 8}" y="{margin_top + 4}" font-size="11" fill="#6b7280" text-anchor="end">{y_max:.3f}</text>',
		"</svg>",
	]
	with open(filepath, "w", encoding="utf-8") as f:
		f.write("\n".join(lines))


def build_detector_histogram_profile(
	detector: LinearDetector,
	hits: Optional[Sequence[Dict[str, float]]] = None,
	bin_width_um: float = DETECTOR_HIST_BIN_WIDTH_UM,
	use_intensity_weights: bool = False,
	cover_full_detector: bool = False,
) -> Tuple[List[float], List[float], float]:
	hit_rows = list(detector.hits if hits is None else hits)
	bin_width_mm = max(EPS, bin_width_um * 1e-3)
	if hit_rows and (not cover_full_detector):
		x_positions = [detector.ruler_value_mm(h.get("position_mm", 0.0)) for h in hit_rows]
		x_min = min(x_positions)
		x_max = max(x_positions)
		# Add one empty bin on each side so peak width labels are not clipped at edges.
		x_min -= bin_width_mm
		x_max += bin_width_mm
	else:
		u_min, u_max = detector.u_bounds()
		x_min = min(detector.ruler_value_mm(u_min), detector.ruler_value_mm(u_max))
		x_max = max(detector.ruler_value_mm(u_min), detector.ruler_value_mm(u_max))
	if x_max - x_min <= EPS:
		x_max = x_min + bin_width_mm
	bin_count = max(1, int(ceil((x_max - x_min) / bin_width_mm)))
	centers = [x_min + (i + 0.5) * bin_width_mm for i in range(bin_count)]
	bin_values = [0.0 for _ in range(bin_count)]

	for hit in hit_rows:
		x = detector.ruler_value_mm(hit.get("position_mm", 0.0))
		idx = int((x - x_min) / bin_width_mm)
		if idx < 0:
			idx = 0
		if idx >= bin_count:
			idx = bin_count - 1
		if use_intensity_weights:
			bin_values[idx] += max(0.0, hit.get("intensity", 0.0))
		else:
			bin_values[idx] += 1.0

	return centers, bin_values, bin_width_mm


def _detect_histogram_peaks(values: Sequence[float], min_fraction: float = 0.08) -> List[int]:
	if not values:
		return []
	y_max = max(values)
	if y_max <= EPS:
		return []
	threshold = y_max * max(0.0, min_fraction)
	peaks: List[int] = []
	for i, y in enumerate(values):
		if y < threshold:
			continue
		left = values[i - 1] if i > 0 else -1.0
		right = values[i + 1] if i + 1 < len(values) else -1.0
		if y >= left and y >= right and (y > left or y > right):
			peaks.append(i)
	return peaks


def _estimate_peak_fwhm(xs: Sequence[float], ys: Sequence[float], peak_idx: int) -> Tuple[float, float, float]:
	if not xs or not ys or peak_idx < 0 or peak_idx >= len(ys):
		return float("nan"), float("nan"), float("nan")
	peak_val = ys[peak_idx]
	if peak_val <= EPS:
		return float("nan"), float("nan"), float("nan")
	half = 0.5 * peak_val

	left_cross = float("nan")
	i = peak_idx
	while i > 0 and ys[i] >= half:
		i -= 1
	if i > 0 or (i == 0 and ys[i] < half):
		x0, x1 = xs[i], xs[i + 1]
		y0, y1 = ys[i], ys[i + 1]
		if abs(y1 - y0) > EPS:
			left_cross = x0 + (half - y0) * (x1 - x0) / (y1 - y0)

	right_cross = float("nan")
	i = peak_idx
	while i + 1 < len(ys) and ys[i] >= half:
		i += 1
	if i < len(ys) and ys[i] < half and i - 1 >= 0:
		x0, x1 = xs[i - 1], xs[i]
		y0, y1 = ys[i - 1], ys[i]
		if abs(y1 - y0) > EPS:
			right_cross = x0 + (half - y0) * (x1 - x0) / (y1 - y0)

	if left_cross != left_cross or right_cross != right_cross:
		return float("nan"), left_cross, right_cross
	return max(0.0, right_cross - left_cross), left_cross, right_cross


def measure_focal_point_widths(
	detector: LinearDetector,
	bin_width_um: float = DETECTOR_HIST_BIN_WIDTH_UM,
	cluster_width_mm: float = DETECTOR_PEAK_CLUSTER_WIDTH_MM,
) -> List[Dict[str, float]]:
	if not detector.hits:
		return []

	cluster_w = max(EPS, cluster_width_mm)
	hits_with_pos = sorted(
		[(detector.ruler_value_mm(h.get("position_mm", 0.0)), h) for h in detector.hits],
		key=lambda t: t[0],
	)

	clusters: List[List[Dict[str, float]]] = []
	current_cluster: List[Dict[str, float]] = [hits_with_pos[0][1]]
	prev_pos = hits_with_pos[0][0]
	for pos, hit in hits_with_pos[1:]:
		if (pos - prev_pos) <= cluster_w:
			current_cluster.append(hit)
		else:
			clusters.append(current_cluster)
			current_cluster = [hit]
		prev_pos = pos
	clusters.append(current_cluster)

	centers, hist_vals, bin_width_mm = build_detector_histogram_profile(
		detector,
		bin_width_um=bin_width_um,
		use_intensity_weights=False,
		cover_full_detector=False,
	)
	if not hist_vals:
		return []
	y_max = max(hist_vals)
	if y_max <= EPS:
		return []

	peaks: List[Dict[str, float]] = []
	for cluster_hits in clusters:
		cluster_positions = sorted(detector.ruler_value_mm(h.get("position_mm", 0.0)) for h in cluster_hits)
		c_min = cluster_positions[0]
		c_max = cluster_positions[-1]
		candidate_indices = [
			i for i, c in enumerate(centers)
			if (c_min - 0.5 * bin_width_mm - EPS) <= c <= (c_max + 0.5 * bin_width_mm + EPS)
		]
		if not candidate_indices:
			continue
		peak_idx = max(candidate_indices, key=lambda j: hist_vals[j])
		fwhm_mm, left_x, right_x = _estimate_peak_fwhm(centers, hist_vals, peak_idx)
		if fwhm_mm != fwhm_mm:
			fallback_w = max(bin_width_mm, c_max - c_min)
			fwhm_mm = fallback_w
			left_x = centers[peak_idx] - 0.5 * fallback_w
			right_x = centers[peak_idx] + 0.5 * fallback_w
		peaks.append(
			{
				"peak_center_mm": centers[peak_idx],
				"peak_count": hist_vals[peak_idx],
				"fwhm_mm": max(0.0, fwhm_mm),
				"left_mm": left_x,
				"right_mm": right_x,
			}
		)

	return peaks


def plot_detector_output(filepath: str, detector: LinearDetector, bin_width_um: float = DETECTOR_HIST_BIN_WIDTH_UM) -> None:
	fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160)
	fig.patch.set_facecolor("#ffffff")
	ax.set_facecolor("#ffffff")
	ax.set_title("Detector Hit Histogram", fontsize=12, color="#111827")
	ax.set_xlabel("Detector position (mm, side-zero)", fontsize=10, color="#374151")
	ax.set_ylabel("Ray count / bin", fontsize=10, color="#374151")
	ax.xaxis.set_major_locator(MultipleLocator(5.0))
	ax.xaxis.set_minor_locator(MultipleLocator(1.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)
	ax.tick_params(which="major", labelsize=8, colors="#374151", length=4)
	ax.tick_params(which="minor", colors="#94a3b8", length=2)
	for spine in ax.spines.values():
		spine.set_color("#94a3b8")
		spine.set_linewidth(0.9)

	if not detector.hits:
		ax.text(0.5, 0.5, "No detector hits", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	centers, hist_vals, bin_width_mm = build_detector_histogram_profile(
		detector,
		bin_width_um=bin_width_um,
		use_intensity_weights=False,
		cover_full_detector=True,
	)
	peak = max(hist_vals) if hist_vals else 0.0
	ax.bar(
		centers,
		hist_vals,
		width=bin_width_mm * 0.94,
		color="#93c5fd",
		edgecolor="#1e3a8a",
		linewidth=0.25,
		zorder=3,
	)

	focal_peak_rows = measure_focal_point_widths(detector, bin_width_um=bin_width_um)
	for row in focal_peak_rows:
		peak_center = row["peak_center_mm"]
		peak_count = row["peak_count"]
		fwhm_mm = row["fwhm_mm"]
		left_x = row["left_mm"]
		right_x = row["right_mm"]
		half = 0.5 * peak_count
		ax.plot([left_x, right_x], [half, half], color="#b45309", linewidth=1.3, zorder=5)
		ax.text(
			peak_center,
			peak_count * 1.02,
			f"{fwhm_mm * 1e3:.1f} um",
			ha="center",
			va="bottom",
			fontsize=6.7,
			color="#7c2d12",
			rotation=0,
			zorder=6,
		)

	u_min, u_max = detector.u_bounds()
	det_x_min = min(detector.ruler_value_mm(u_min), detector.ruler_value_mm(u_max))
	det_x_max = max(detector.ruler_value_mm(u_min), detector.ruler_value_mm(u_max))
	ax.set_xlim(det_x_min, det_x_max)
	ax.set_ylim(0.0, peak * 1.1 if peak > 0.0 else 1.0)
	occupied_span_mm = float("nan")
	occupied_max_from_zero_mm = float("nan")
	if detector.hits:
		hit_xs = [detector.ruler_value_mm(h.get("position_mm", 0.0)) for h in detector.hits]
		occ_min = min(hit_xs)
		occ_max = max(hit_xs)
		occupied_span_mm = max(0.0, occ_max - occ_min)
		occupied_max_from_zero_mm = max(0.0, occ_max)
		ax.axvline(occ_min, color="#475569", linewidth=1.0, linestyle=":", zorder=4, alpha=0.8)
		ax.axvline(occ_max, color="#475569", linewidth=1.0, linestyle=":", zorder=4, alpha=0.8)
		ax.axvspan(occ_min, occ_max, color="#cbd5e1", alpha=0.18, zorder=1)
	ax.text(
		0.02,
		0.96,
		f"Bin width: {bin_width_um:.3f} um\nY-axis is number of rays in each detector bin\n"
		f"Peak clusters merge hits within {DETECTOR_PEAK_CLUSTER_WIDTH_MM:.1f} mm\n"
		f"Detector width shown: {det_x_max - det_x_min:.3f} mm\n"
		f"Hit occupied span (max-min): {occupied_span_mm:.3f} mm\n"
		f"Hit max from side-zero: {occupied_max_from_zero_mm:.3f} mm",
		transform=ax.transAxes,
		ha="left",
		va="top",
		fontsize=8.0,
		color="#334155",
		bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", alpha=0.92),
	)
	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def plot_detector_intensity_vs_position(filepath: str, detector: LinearDetector) -> None:
	fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160)
	fig.patch.set_facecolor("#ffffff")
	ax.set_facecolor("#ffffff")
	ax.set_title("Detector Intensity vs Position", fontsize=12, color="#111827")
	ax.set_xlabel("Detector position (mm, side-zero)", fontsize=10, color="#374151")
	ax.set_ylabel("Summed intensity", fontsize=10, color="#374151")
	ax.xaxis.set_major_locator(MultipleLocator(5.0))
	ax.xaxis.set_minor_locator(MultipleLocator(1.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)

	if not detector.hits:
		ax.text(0.5, 0.5, "No detector hits", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	by_pos: Dict[float, float] = {}
	for hit in detector.hits:
		x = detector.ruler_value_mm(hit.get("position_mm", 0.0))
		x_key = round(x, 9)
		by_pos[x_key] = by_pos.get(x_key, 0.0) + max(0.0, hit.get("intensity", 0.0))

	xs = sorted(by_pos.keys())
	ys = [by_pos[x] for x in xs]
	ax.plot(xs, ys, color="#1d4ed8", linewidth=1.8, alpha=0.82, zorder=2)
	ax.scatter(xs, ys, s=24, color="#38bdf8", edgecolors="#1f2937", linewidths=0.3, zorder=3)

	u_min, u_max = detector.u_bounds()
	x_min = detector.ruler_value_mm(u_min)
	x_max = detector.ruler_value_mm(u_max)
	ax.set_xlim(min(x_min, x_max), max(x_min, x_max))
	y_peak = max(ys) if ys else 1.0
	ax.set_ylim(0.0, y_peak * 1.1 if y_peak > 0.0 else 1.0)

	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def aggregate_detector_by_wavelength(detector: LinearDetector) -> Tuple[List[float], List[float]]:
	bins: Dict[float, float] = {}
	for hit in detector.hits:
		wl = round(hit["wavelength_nm"], 6)
		bins[wl] = bins.get(wl, 0.0) + hit["intensity"]
	wls = sorted(bins.keys())
	vals = [bins[wl] for wl in wls]
	return wls, vals


def strongest_position_per_wavelength(detector: LinearDetector) -> List[Tuple[float, float, float]]:
	best: Dict[float, Dict[str, float]] = {}
	for hit in detector.hits:
		wl = round(hit["wavelength_nm"], 6)
		prev = best.get(wl)
		if prev is None or hit["intensity"] > prev["intensity"]:
			best[wl] = hit
	rows = [(wl, best[wl]["position_mm"], best[wl]["intensity"]) for wl in sorted(best.keys())]
	return rows


def gaussian_smooth_nonuniform(xs: Sequence[float], ys: Sequence[float], sigma_x: float) -> List[float]:
	if sigma_x <= EPS or len(xs) != len(ys) or len(xs) < 2:
		return list(ys)
	out: List[float] = []
	inv = 1.0 / (2.0 * sigma_x * sigma_x)
	for xi in xs:
		ws: List[float] = []
		for xj in xs:
			d = xj - xi
			ws.append(exp(-(d * d) * inv))
		norm = sum(ws)
		if norm <= EPS:
			out.append(0.0)
		else:
			out.append(sum(w * y for w, y in zip(ws, ys)) / norm)
	return out


def build_probe_scene(
	offset_mm: float,
	min_wl_nm: float,
	max_wl_nm: float,
	step_nm: float,
) -> Tuple[DirectedSource, List[OpticalElement], WavefrontProbe]:
	_, elements, detectors, _ = build_spectrometer_scene()
	det = detectors[0]
	probe_position = v_add(det.position, v_scale(det.normal(), offset_mm))
	probe = WavefrontProbe(
		id="WF_PROBE",
		position=probe_position,
		rotation_deg=det.rotation_deg,
		width_mm=max(WAVEFRONT_PROBE_WIDTH_MM, det.width_mm),
		transparent=True,
	)
	elements_probe: List[OpticalElement] = [e for e in elements if not isinstance(e, LinearDetector)]
	elements_probe.append(probe)
	center_wl = 0.5 * (min_wl_nm + max_wl_nm)
	src = DirectedSource(
		id="src-wavefront",
		position=(X_S_MM, 0.0),
		rotation_deg=SOURCE_ROTATION_DEG,
		angular_width_deg=THETA_DIVERGENCE_DEG,
		ray_count=SOURCE_RAY_COUNT,
		wavelength_nm=center_wl,
		power=1.0,
	)
	return src, elements_probe, probe


def run_uniform_broadband_scan(
	min_wl_nm: float,
	max_wl_nm: float,
	step_nm: float,
	include_wavefront: bool = False,
	wavefront_probe_offset_mm: float = WAVEFRONT_PROBE_OFFSET_MM,
) -> List[Dict[str, float]]:
	rows: List[Dict[str, float]] = []
	if step_nm <= 0.0 or max_wl_nm < min_wl_nm:
		return rows

	_, elements_scan, detectors_scan, _ = build_spectrometer_scene()
	detector_scan = detectors_scan[0]
	wf_src: Optional[DirectedSource] = None
	elements_probe: List[OpticalElement] = []
	wf_probe: Optional[WavefrontProbe] = None
	if include_wavefront:
		wf_src, elements_probe, wf_probe = build_probe_scene(
			wavefront_probe_offset_mm,
			min_wl_nm,
			max_wl_nm,
			step_nm,
		)

	count = int(floor((max_wl_nm - min_wl_nm) / step_nm)) + 1
	for i in range(count):
		wl = min_wl_nm + i * step_nm
		src = DirectedSource(
			id="src-uniform-scan",
			position=(X_S_MM, 0.0),
			rotation_deg=SOURCE_ROTATION_DEG,
			angular_width_deg=THETA_DIVERGENCE_DEG,
			ray_count=SOURCE_RAY_COUNT,
			wavelength_nm=wl,
			power=1.0,
		)
		emitted = sum(ray.intensity for ray in src.emit())
		detector_scan.hits.clear()
		trace(sources=[src], elements=elements_scan, max_bounces=8, intensity_cutoff=1e-5)
		detected = sum(hit["intensity"] for hit in detector_scan.hits)
		sensitivity = 100.0 * (detected / emitted) if emitted > EPS else 0.0

		chief_u = float("nan")
		chief_theta_deg = float("nan")
		spot_sigma_mm = float("nan")
		spot_fwhm_mm = float("nan")
		hist_peak_center_side_zero_mm = float("nan")
		hist_peak_fwhm_mm = float("nan")
		if detector_scan.hits:
			best_hit = max(detector_scan.hits, key=lambda h: h["intensity"])
			chief_u = best_hit["position_mm"]
			chief_theta_deg = degrees(atan2(best_hit.get("dir_y", 0.0), best_hit.get("dir_x", 1.0)))
			weights = [max(0.0, h.get("intensity", 0.0)) for h in detector_scan.hits]
			w_sum = sum(weights)
			if w_sum > EPS:
				positions = [h.get("position_mm", 0.0) for h in detector_scan.hits]
				u_mean = sum(w * u for w, u in zip(weights, positions)) / w_sum
				var_u = sum(w * (u - u_mean) * (u - u_mean) for w, u in zip(weights, positions)) / w_sum
				spot_sigma_mm = sqrt(max(0.0, var_u))
				spot_fwhm_mm = 2.355 * spot_sigma_mm

			h_centers, h_vals, _ = build_detector_histogram_profile(
				detector_scan,
				hits=detector_scan.hits,
				bin_width_um=DETECTOR_HIST_BIN_WIDTH_UM,
				use_intensity_weights=False,
			)
			if h_vals and max(h_vals) > EPS:
				peak_idx = max(range(len(h_vals)), key=lambda j: h_vals[j])
				hist_peak_center_side_zero_mm = h_centers[peak_idx]
				fwhm_mm, _, _ = _estimate_peak_fwhm(h_centers, h_vals, peak_idx)
				if fwhm_mm == fwhm_mm:
					hist_peak_fwhm_mm = fwhm_mm
					spot_fwhm_mm = fwhm_mm

		wf_u = float("nan")
		wf_theta_deg = float("nan")
		wf_probe_side_zero = float("nan")
		wf_focus_distance_mm = float("nan")
		wf_focus_plane_offset_mm = float("nan")
		wf_focus_point_x_mm = float("nan")
		wf_focus_point_y_mm = float("nan")
		wf_focal_spot_diameter_mm = float("nan")
		wf_focal_spot_fwhm_mm = float("nan")
		if include_wavefront and wf_src is not None and wf_probe is not None:
			wf_src.wavelength_nm = wl
			wf_probe.hits.clear()
			trace(sources=[wf_src], elements=elements_probe, max_bounces=8, intensity_cutoff=1e-5)
			post_m2_hits = _filter_post_m2_probe_hits(wf_probe.hits)
			if post_m2_hits:
				best_probe = max(post_m2_hits, key=lambda h: h["intensity"])
				wf_u = best_probe["position_mm"]
				wf_theta_deg = degrees(atan2(best_probe.get("dir_y", 0.0), best_probe.get("dir_x", 1.0)))
				wf_probe_side_zero = detector_scan.ruler_value_mm(wf_u)
				focus_point = _estimate_focus_point_from_hits(post_m2_hits)
				if focus_point is not None:
					wf_focus_point_x_mm = focus_point[0]
					wf_focus_point_y_mm = focus_point[1]
					probe_point = (best_probe.get("x_mm", 0.0), best_probe.get("y_mm", 0.0))
					wf_focus_distance_mm = v_len(v_sub(focus_point, probe_point))
					focus_rel = v_sub(focus_point, detector_scan.position)
					wf_focus_plane_offset_mm = v_dot(focus_rel, detector_scan.normal())
					chief_dir = (best_probe.get("dir_x", 1.0), best_probe.get("dir_y", 0.0))
					wf_focal_spot_diameter_mm, wf_focal_spot_fwhm_mm = _measure_wavefront_focus_spot(
						post_m2_hits,
						focus_point,
						chief_dir,
					)

		rows.append(
			{
				"wavelength_nm": wl,
				"incident_power": emitted,
				"detected_power": detected,
				"sensitivity_percent": sensitivity,
				"chief_u_mm": chief_u,
				"chief_theta_deg": chief_theta_deg,
				"spot_sigma_mm": spot_sigma_mm,
				"spot_fwhm_mm": spot_fwhm_mm,
				"hist_peak_center_side_zero_mm": hist_peak_center_side_zero_mm,
				"hist_peak_fwhm_mm": hist_peak_fwhm_mm,
				"wavefront_u_mm": wf_u,
				"wavefront_probe_side_zero_mm": wf_probe_side_zero,
				"wavefront_theta_deg": wf_theta_deg,
				"wavefront_focus_distance_mm": wf_focus_distance_mm,
				"wavefront_focus_plane_offset_mm": wf_focus_plane_offset_mm,
				"wavefront_focus_point_x_mm": wf_focus_point_x_mm,
				"wavefront_focus_point_y_mm": wf_focus_point_y_mm,
				"wavefront_focal_spot_diameter_mm": wf_focal_spot_diameter_mm,
				"wavefront_focal_spot_fwhm_mm": wf_focal_spot_fwhm_mm,
			}
		)
	return rows


def estimate_focal_points_over_wavelength(
	min_wl_nm: float,
	max_wl_nm: float,
	step_nm: float,
	probe_offset_mm: float = WAVEFRONT_PROBE_OFFSET_MM,
) -> List[Tuple[float, float, float]]:
	rows: List[Tuple[float, float, float]] = []
	if step_nm <= 0.0 or max_wl_nm < min_wl_nm:
		return rows
	wf_src, elements_probe, wf_probe = build_probe_scene(
		probe_offset_mm,
		min_wl_nm,
		max_wl_nm,
		step_nm,
	)
	count = int(floor((max_wl_nm - min_wl_nm) / step_nm)) + 1
	for i in range(count):
		wl = min_wl_nm + i * step_nm
		wf_src.wavelength_nm = wl
		wf_probe.hits.clear()
		trace(sources=[wf_src], elements=elements_probe, max_bounces=8, intensity_cutoff=1e-5)
		post_m2_hits = _filter_post_m2_probe_hits(wf_probe.hits)
		if not post_m2_hits:
			continue
		focus_point = _estimate_focus_point_from_hits(post_m2_hits)
		if focus_point is None:
			continue
		rows.append((wl, focus_point[0], focus_point[1]))
	return rows


def _curvature_radius_from_angle_vs_u(samples: Sequence[Tuple[float, float]]) -> float:
	if len(samples) < 2:
		return 0.0
	radii: List[float] = []
	for (u0, th0), (u1, th1) in zip(samples, samples[1:]):
		du = u1 - u0
		if abs(du) <= EPS:
			continue
		dth = radians(th1 - th0)
		if abs(dth) <= EPS:
			continue
		radii.append(abs(du / dth))
	return median(radii) if radii else 0.0


def _estimate_focus_point_from_hits(hits: Sequence[Dict[str, float]]) -> Optional[Tuple[float, float]]:
	# Least-squares 2D intersection of traced ray lines at the wavefront probe.
	if len(hits) < 2:
		return None
	a11 = 0.0
	a12 = 0.0
	a22 = 0.0
	b1 = 0.0
	b2 = 0.0
	used = 0
	for h in hits:
		px = h.get("x_mm", 0.0)
		py = h.get("y_mm", 0.0)
		dx = h.get("dir_x", 1.0)
		dy = h.get("dir_y", 0.0)
		d = v_norm((dx, dy))
		nx, ny = (-d[1], d[0])
		c = nx * px + ny * py
		a11 += nx * nx
		a12 += nx * ny
		a22 += ny * ny
		b1 += nx * c
		b2 += ny * c
		used += 1
	if used < 2:
		return None
	det = a11 * a22 - a12 * a12
	if abs(det) <= EPS:
		return None
	fx = (b1 * a22 - a12 * b2) / det
	fy = (a11 * b2 - a12 * b1) / det
	return (fx, fy)


def _filter_post_m2_probe_hits(hits: Sequence[Dict[str, float]]) -> List[Dict[str, float]]:
	# Focus points should be inferred from rays immediately after reflection on M2.
	return [h for h in hits if h.get("prev_component_id") == "M2"]


def _measure_wavefront_focus_spot(
	hits: Sequence[Dict[str, float]],
	focus_point: Tuple[float, float],
	chief_dir: Tuple[float, float],
) -> Tuple[float, float]:
	# Measure bundle width on a focal plane passing through focus_point, normal to chief_dir.
	if len(hits) < 2:
		return float("nan"), float("nan")
	np = v_norm(chief_dir)
	tp = v_perp(np)
	coords: List[Tuple[float, float]] = []
	for h in hits:
		px = h.get("x_mm", 0.0)
		py = h.get("y_mm", 0.0)
		dx = h.get("dir_x", 1.0)
		dy = h.get("dir_y", 0.0)
		d = v_norm((dx, dy))
		den = v_dot(d, np)
		if abs(den) <= EPS:
			continue
		t = v_dot(v_sub(focus_point, (px, py)), np) / den
		q = v_add((px, py), v_scale(d, t))
		u = v_dot(v_sub(q, focus_point), tp)
		w = max(0.0, h.get("intensity", 0.0))
		coords.append((u, w))
	if len(coords) < 2:
		return float("nan"), float("nan")
	us = [u for u, _ in coords]
	diameter_mm = max(us) - min(us)
	weights = [w for _, w in coords]
	w_sum = sum(weights)
	fwhm_mm = float("nan")
	if w_sum > EPS:
		u_mean = sum(w * u for (u, w) in coords) / w_sum
		var_u = sum(w * (u - u_mean) * (u - u_mean) for (u, w) in coords) / w_sum
		sigma = sqrt(max(0.0, var_u))
		fwhm_mm = 2.355 * sigma
	return max(0.0, diameter_mm), max(0.0, fwhm_mm) if fwhm_mm == fwhm_mm else float("nan")


def _fit_circle_to_points(points: Sequence[Tuple[float, float]]) -> Optional[Tuple[float, float, float]]:
	if len(points) < 3:
		return None
	ordered = sorted(points, key=lambda p: p[0])
	x_min = ordered[0][0]
	x_max = ordered[-1][0]
	if abs(x_max - x_min) <= EPS:
		return None
	x_mid = 0.5 * (x_min + x_max)
	window_half = 0.30 * (x_max - x_min)
	window = [(x, y) for x, y in ordered if abs(x - x_mid) <= window_half]
	if len(window) < 3:
		window = ordered
	rows = []
	rhs = []
	for x, y in window:
		rows.append((2.0 * x, 2.0 * y, 1.0))
		rhs.append(x * x + y * y)
	if len(rows) < 3:
		return None
	if len(rows) == 3:
		solution = _solve_3x3_linear_system(rows, rhs)
	else:
		# Normal equations for the overdetermined fit using all points.
		a11 = a12 = a13 = a22 = a23 = a33 = 0.0
		b1 = b2 = b3 = 0.0
		for (a, b, c), d in zip(rows, rhs):
			a11 += a * a
			a12 += a * b
			a13 += a * c
			a22 += b * b
			a23 += b * c
			a33 += c * c
			b1 += a * d
			b2 += b * d
			b3 += c * d
		solution = _solve_3x3_linear_system(
			((a11, a12, a13), (a12, a22, a23), (a13, a23, a33)),
			(b1, b2, b3),
		)
	if solution is None:
		return None
	center_x, center_y, c_term = solution
	radius_sq = center_x * center_x + center_y * center_y + c_term
	if radius_sq <= EPS:
		return None
	return (center_x, center_y, sqrt(max(EPS, radius_sq)))


def _solve_3x3_linear_system(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Optional[Tuple[float, float, float]]:
	if len(matrix) != 3 or len(vector) != 3:
		return None
	a = [list(row[:3]) for row in matrix[:3]]
	b = [float(vector[0]), float(vector[1]), float(vector[2])]
	for pivot_index in range(3):
		pivot_row = max(range(pivot_index, 3), key=lambda r: abs(a[r][pivot_index]))
		if abs(a[pivot_row][pivot_index]) <= EPS:
			return None
		if pivot_row != pivot_index:
			a[pivot_index], a[pivot_row] = a[pivot_row], a[pivot_index]
			b[pivot_index], b[pivot_row] = b[pivot_row], b[pivot_index]
		pivot = a[pivot_index][pivot_index]
		for col in range(pivot_index, 3):
			a[pivot_index][col] /= pivot
		b[pivot_index] /= pivot
		for row in range(3):
			if row == pivot_index:
				continue
			factor = a[row][pivot_index]
			if abs(factor) <= EPS:
				continue
			for col in range(pivot_index, 3):
				a[row][col] -= factor * a[pivot_index][col]
			b[row] -= factor * b[pivot_index]
	return (b[0], b[1], b[2])


def _radius_of_curvature_from_center_samples(samples: Sequence[Tuple[float, float]]) -> float:
	# Fit a local quadratic around the middle of the probe and evaluate curvature there.
	if len(samples) < 3:
		return 0.0
	ordered = sorted(samples, key=lambda s: s[0])
	x_min = ordered[0][0]
	x_max = ordered[-1][0]
	if abs(x_max - x_min) <= EPS:
		return 0.0
	x_mid = 0.5 * (x_min + x_max)
	half_window = 0.25 * (x_max - x_min)
	window = [(x, y) for x, y in ordered if abs(x - x_mid) <= half_window]
	if len(window) < 3:
		window = ordered
	shifted_xs = [x - x_mid for x, _ in window]
	ys = [y for _, y in window]
	n = float(len(window))
	s1 = sum(shifted_xs)
	s2 = sum(x * x for x in shifted_xs)
	s3 = sum(x * x * x for x in shifted_xs)
	s4 = sum(x * x * x * x for x in shifted_xs)
	t0 = sum(ys)
	t1 = sum(x * y for x, y in zip(shifted_xs, ys))
	t2 = sum((x * x) * y for x, y in zip(shifted_xs, ys))
	coeffs = _solve_3x3_linear_system(
		((s4, s3, s2), (s3, s2, s1), (s2, s1, n)),
		(t2, t1, t0),
	)
	if coeffs is None:
		return 0.0
	a, b, _ = coeffs
	curvature_den = abs(2.0 * a)
	if curvature_den <= EPS:
		return 0.0
	return ((1.0 + b * b) ** 1.5) / curvature_den


def _local_inverse_dispersion_samples(chief_samples: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
	# Returns list of (wavelength_nm, nm_per_mm) using local finite differences.
	if len(chief_samples) < 2:
		return []
	out: List[Tuple[float, float]] = []
	for i, (wl_i, u_i) in enumerate(chief_samples):
		if i == 0:
			wl_j, u_j = chief_samples[i + 1]
		elif i == len(chief_samples) - 1:
			wl_j, u_j = chief_samples[i - 1]
		else:
			wl_prev, u_prev = chief_samples[i - 1]
			wl_next, u_next = chief_samples[i + 1]
			d_wl = wl_next - wl_prev
			d_u = u_next - u_prev
			if abs(d_wl) <= EPS or abs(d_u) <= EPS:
				continue
			out.append((wl_i, abs(d_wl / d_u)))
			continue

		d_wl = wl_j - wl_i
		d_u = u_j - u_i
		if abs(d_wl) <= EPS or abs(d_u) <= EPS:
			continue
		out.append((wl_i, abs(d_wl / d_u)))
	return out


def summarize_configuration_stats(
	scan_rows: Sequence[Dict[str, float]],
	spatial_resolution_mm: float = RESOLUTION_SPATIAL_MM,
) -> Dict[str, float]:
	def estimate_incident_lengths_mm(
		mid_wl_nm: float,
		order_abs_value: int,
		detector_positions_side_zero_mm: Sequence[float],
	) -> Dict[str, float]:
		# Beam-footprint chain based on the user's geometric relations.
		theta_d_rad = radians(0.5 * THETA_DIVERGENCE_DEG)
		theta_c_rad = radians(THETA_C_DEG)
		alpha_rad_local = radians(ALPHA_DEG)
		grating_spacing_mm = 1.0 / GRATING_GROOVES_PER_MM

		w_c_mm = 2.0 * M1_FOCAL_LENGTH_MM * cos(theta_c_rad) * tan(theta_d_rad)
		w_g_mm = w_c_mm * cos(theta_c_rad)

		sin_beta = order_abs_value * ((mid_wl_nm * 1e-6) / grating_spacing_mm) - sin(alpha_rad_local)
		sin_beta = max(-1.0, min(1.0, sin_beta))
		beta_rad = asin(sin_beta)
		w_f_mm = w_g_mm * (cos(beta_rad) / max(EPS, cos(alpha_rad_local)))

		if detector_positions_side_zero_mm:
			det_incident_mm = max(detector_positions_side_zero_mm) - min(detector_positions_side_zero_mm)
		else:
			det_incident_mm = 0.0

		return {
			"incident_length_m1_mm": min(M1_DIAMETER_MM, max(0.0, w_c_mm)),
			"incident_length_grating_mm": min(GRATING_WIDTH_MM, max(0.0, w_g_mm)),
			"incident_length_m2_mm": min(M2_DIAMETER_MM, max(0.0, w_f_mm)),
			"incident_length_detector_mm": max(0.0, det_incident_mm),
		}

	if GRATING_PRIMARY_ORDER != 0:
		order_abs = abs(GRATING_PRIMARY_ORDER)
	else:
		nonzero_orders = [abs(m) for m in GRATING_ORDERS if m != 0]
		order_abs = nonzero_orders[0] if nonzero_orders else 1
	illuminated_width_mm = max(EPS, min(GRATING_ILLUMINATED_WIDTH_MM, GRATING_WIDTH_MM))
	illuminated_grooves = max(EPS, illuminated_width_mm * GRATING_GROOVES_PER_MM)

	if not scan_rows:
		incident_lengths_empty = estimate_incident_lengths_mm(0.0, order_abs, [])
		return {
			"input_brightness_norm": 1.0,
			"detected_brightness_norm": 0.0,
			"throughput_percent": 0.0,
			"resolution_spatial_mm": spatial_resolution_mm,
			"dispersion_mm_per_nm": 0.0,
			"dispersion_nm_per_mm": 0.0,
			"delta_lambda_pixel_nm": 0.0,
			"delta_lambda_detector_nm": 0.0,
			"delta_lambda_grating_nm": 0.0,
			"delta_lambda_combined_nm": 0.0,
			"delta_lambda_combined_min_nm": 0.0,
			"delta_lambda_combined_max_nm": 0.0,
			"central_wavelength_nm": 0.0,
			"incident_length_m1_mm": incident_lengths_empty["incident_length_m1_mm"],
			"incident_length_grating_mm": incident_lengths_empty["incident_length_grating_mm"],
			"incident_length_m2_mm": incident_lengths_empty["incident_length_m2_mm"],
			"incident_length_detector_mm": incident_lengths_empty["incident_length_detector_mm"],
			"grating_order_for_resolution": float(order_abs),
			"grating_illuminated_width_mm": illuminated_width_mm,
			"illuminated_grooves": illuminated_grooves,
			"resolving_power_pixel": 0.0,
			"resolving_power_detector": 0.0,
			"resolving_power_grating": 0.0,
			"resolving_power_combined": 0.0,
			"convolution_sigma_nm": 0.0,
			"unique_wavelength_hits": 0.0,
			"wavefront_curvature_radius_mm": 0.0,
			"wavefront_circle_center_x_mm": 0.0,
			"wavefront_circle_center_y_mm": 0.0,
			"focus_fit_slope_mm_per_mm": 0.0,
			"focus_fit_intercept_mm": 0.0,
			"focus_fit_mean_distance_mm": 0.0,
			"detector_forward_toward_m2_mm": 0.0,
			"detector_backward_away_m2_mm": 0.0,
			"detector_rotation_adjust_deg": 0.0,
			"detector_hist_bin_width_um": DETECTOR_HIST_BIN_WIDTH_UM,
			"detector_hist_peak_fwhm_median_mm": 0.0,
			"detector_hist_peak_fwhm_median_nm": 0.0,
			"detector_hist_peak_fwhm_max_mm": 0.0,
			"detector_hist_peak_fwhm_max_wavelength_nm": 0.0,
			"wavefront_focal_spot_diameter_median_mm": 0.0,
			"wavefront_focal_spot_diameter_max_mm": 0.0,
			"wavefront_focal_spot_diameter_max_wavelength_nm": 0.0,
			"wavefront_focal_spot_fwhm_median_mm": 0.0,
		}

	emitted_total = sum(r["incident_power"] for r in scan_rows)
	detected_total = sum(r["detected_power"] for r in scan_rows)
	throughput = 0.0 if emitted_total <= EPS else detected_total / emitted_total

	chief_samples = [
		(r["wavelength_nm"], r["chief_u_mm"])
		for r in scan_rows
		if not (r["chief_u_mm"] != r["chief_u_mm"])
	]
	chief_samples.sort(key=lambda t: t[0])
	nm_per_mm_samples: List[float] = []
	mm_per_nm_samples: List[float] = []
	for (wl0, u0), (wl1, u1) in zip(chief_samples, chief_samples[1:]):
		d_wl = wl1 - wl0
		d_u = u1 - u0
		if abs(d_wl) <= EPS or abs(d_u) <= EPS:
			continue
		nm_per_mm_samples.append(abs(d_wl / d_u))
		mm_per_nm_samples.append(abs(d_u / d_wl))

	med_nm_per_mm = median(nm_per_mm_samples) if nm_per_mm_samples else 0.0
	med_mm_per_nm = median(mm_per_nm_samples) if mm_per_nm_samples else 0.0
	mid_wl = chief_samples[len(chief_samples) // 2][0] if chief_samples else 0.0
	local_disp = _local_inverse_dispersion_samples(chief_samples)
	if not local_disp:
		local_disp = [(mid_wl, med_nm_per_mm)] if med_nm_per_mm > EPS else []
	detector_positions_side_zero = [
		r.get("hist_peak_center_side_zero_mm", float("nan"))
		for r in scan_rows
		if not (r.get("hist_peak_center_side_zero_mm", float("nan")) != r.get("hist_peak_center_side_zero_mm", float("nan")))
	]
	incident_lengths = estimate_incident_lengths_mm(mid_wl, order_abs, detector_positions_side_zero)

	delta_detector_samples: List[float] = []
	delta_grating_samples: List[float] = []
	delta_total_samples: List[float] = []
	spot_by_wavelength: Dict[float, float] = {}
	for r in scan_rows:
		wl = r.get("wavelength_nm", float("nan"))
		spot = r.get("spot_fwhm_mm", float("nan"))
		if wl != wl or spot != spot:
			continue
		spot_by_wavelength[float(wl)] = max(0.0, float(spot))
	for wl_nm, local_nm_per_mm in local_disp:
		pixel_spatial_mm = max(EPS, spatial_resolution_mm)
		spot_fwhm_mm = spot_by_wavelength.get(wl_nm, float("nan"))
		if spot_fwhm_mm == spot_fwhm_mm:
			detector_effective_spatial_mm = max(pixel_spatial_mm, spot_fwhm_mm)
		else:
			detector_effective_spatial_mm = pixel_spatial_mm
		delta_detector = local_nm_per_mm * detector_effective_spatial_mm
		delta_grating = wl_nm / (order_abs * illuminated_grooves)
		delta_total = sqrt(delta_detector * delta_detector + delta_grating * delta_grating)

		delta_detector_samples.append(delta_detector)
		delta_grating_samples.append(delta_grating)
		delta_total_samples.append(delta_total)

	delta_lambda_pixel = (max(EPS, spatial_resolution_mm) / med_mm_per_nm) if med_mm_per_nm > EPS else 0.0
	delta_lambda_detector = median(delta_detector_samples) if delta_detector_samples else delta_lambda_pixel
	delta_lambda_grating = median(delta_grating_samples) if delta_grating_samples else 0.0
	delta_lambda_combined = median(delta_total_samples) if delta_total_samples else 0.0
	delta_lambda_combined_min = min(delta_total_samples) if delta_total_samples else 0.0
	delta_lambda_combined_max = max(delta_total_samples) if delta_total_samples else 0.0

	resolving_power_pixel = 0.0 if delta_lambda_pixel <= EPS else (mid_wl / delta_lambda_pixel)
	resolving_power_detector = 0.0 if delta_lambda_detector <= EPS else (mid_wl / delta_lambda_detector)
	resolving_power_grating = 0.0 if delta_lambda_grating <= EPS else (mid_wl / delta_lambda_grating)
	resolving_power_combined = 0.0 if delta_lambda_combined <= EPS else (mid_wl / delta_lambda_combined)
	convolution_sigma_nm = delta_lambda_combined / 2.355 if delta_lambda_combined > EPS else 0.0

	focus_point_samples = [
		(r.get("wavefront_focus_point_x_mm", float("nan")), r.get("wavefront_focus_point_y_mm", float("nan")))
		for r in scan_rows
		if not (r.get("wavefront_focus_point_x_mm", float("nan")) != r.get("wavefront_focus_point_x_mm", float("nan")))
		and not (r.get("wavefront_focus_point_y_mm", float("nan")) != r.get("wavefront_focus_point_y_mm", float("nan")))
	]
	circle_fit = _fit_circle_to_points(focus_point_samples)
	wf_radius_mm = 0.0
	wf_circle_center_x_mm = 0.0
	wf_circle_center_y_mm = 0.0
	if circle_fit is not None:
		wf_circle_center_x_mm, wf_circle_center_y_mm, wf_radius_mm = circle_fit
	else:
		wf_samples = [
			(r["wavefront_u_mm"], r["wavefront_theta_deg"])
			for r in scan_rows
			if not (r["wavefront_u_mm"] != r["wavefront_u_mm"])
			and not (r["wavefront_theta_deg"] != r["wavefront_theta_deg"])
		]
		wf_samples.sort(key=lambda x: x[0])
		wf_radius_mm = _curvature_radius_from_angle_vs_u(wf_samples)

	focus_samples = [
		(r.get("wavefront_probe_side_zero_mm", float("nan")), r.get("wavefront_focus_plane_offset_mm", float("nan")))
		for r in scan_rows
		if not (r.get("wavefront_probe_side_zero_mm", float("nan")) != r.get("wavefront_probe_side_zero_mm", float("nan")))
		and not (r.get("wavefront_focus_plane_offset_mm", float("nan")) != r.get("wavefront_focus_plane_offset_mm", float("nan")))
	]
	focus_fit_slope = 0.0
	focus_fit_intercept = 0.0
	focus_fit_mean_distance = 0.0
	detector_forward_toward_m2_mm = 0.0
	detector_backward_away_m2_mm = 0.0
	detector_rotation_adjust_deg = 0.0
	if len(focus_samples) >= 2:
		xs_fit = [s[0] for s in focus_samples]
		ys_fit = [s[1] for s in focus_samples]
		x_mean_fit = sum(xs_fit) / len(xs_fit)
		y_mean_fit = sum(ys_fit) / len(ys_fit)
		var_x_fit = sum((x - x_mean_fit) * (x - x_mean_fit) for x in xs_fit)
		if var_x_fit > EPS:
			focus_fit_slope = sum((x - x_mean_fit) * (y - y_mean_fit) for x, y in zip(xs_fit, ys_fit)) / var_x_fit
		focus_fit_intercept = y_mean_fit - focus_fit_slope * x_mean_fit
		focus_fit_mean_distance = y_mean_fit
		_, elements_ref, detectors_ref, _ = build_spectrometer_scene()
		det_ref = detectors_ref[0]
		m2_ref = next((e for e in elements_ref if isinstance(e, ConcaveMirror) and e.id == "M2"), None)
		toward_sign = 1.0
		if m2_ref is not None:
			toward_dir = v_norm(v_sub(m2_ref.position, det_ref.position))
			toward_sign = 1.0 if v_dot(det_ref.normal(), toward_dir) >= 0.0 else -1.0
		forward_signed_mm = toward_sign * focus_fit_mean_distance
		if forward_signed_mm >= 0.0:
			detector_forward_toward_m2_mm = forward_signed_mm
		else:
			detector_backward_away_m2_mm = -forward_signed_mm
		# Small-angle correction to make focus line parallel to detector (flatten slope).
		detector_rotation_adjust_deg = -degrees(atan2(focus_fit_slope, 1.0))

	hist_fwhm_pairs = [
		(r.get("wavelength_nm", float("nan")), r.get("hist_peak_fwhm_mm", float("nan")))
		for r in scan_rows
		if not (r.get("hist_peak_fwhm_mm", float("nan")) != r.get("hist_peak_fwhm_mm", float("nan")))
	]
	hist_fwhm_vals_mm = [max(0.0, v) for _, v in hist_fwhm_pairs]
	hist_fwhm_median_mm = median(hist_fwhm_vals_mm) if hist_fwhm_vals_mm else 0.0
	hist_fwhm_median_nm = hist_fwhm_median_mm * med_nm_per_mm
	hist_fwhm_max_mm = 0.0
	hist_fwhm_max_wl = 0.0
	if hist_fwhm_pairs:
		hist_fwhm_max_wl, hist_fwhm_max_mm = max(hist_fwhm_pairs, key=lambda t: t[1])

	wf_spot_diam_pairs = [
		(r.get("wavelength_nm", float("nan")), r.get("wavefront_focal_spot_diameter_mm", float("nan")))
		for r in scan_rows
		if not (r.get("wavefront_focal_spot_diameter_mm", float("nan")) != r.get("wavefront_focal_spot_diameter_mm", float("nan")))
	]
	wf_spot_fwhm_vals = [
		r.get("wavefront_focal_spot_fwhm_mm", float("nan"))
		for r in scan_rows
		if not (r.get("wavefront_focal_spot_fwhm_mm", float("nan")) != r.get("wavefront_focal_spot_fwhm_mm", float("nan")))
	]
	wf_spot_diam_vals_mm = [max(0.0, v) for _, v in wf_spot_diam_pairs]
	wf_spot_diam_median_mm = median(wf_spot_diam_vals_mm) if wf_spot_diam_vals_mm else 0.0
	wf_spot_diam_max_mm = 0.0
	wf_spot_diam_max_wl = 0.0
	if wf_spot_diam_pairs:
		wf_spot_diam_max_wl, wf_spot_diam_max_mm = max(wf_spot_diam_pairs, key=lambda t: t[1])
	wf_spot_fwhm_median_mm = median([max(0.0, v) for v in wf_spot_fwhm_vals]) if wf_spot_fwhm_vals else 0.0

	return {
		"input_brightness_norm": 1.0,
		"detected_brightness_norm": throughput,
		"throughput_percent": throughput * 100.0,
		"resolution_spatial_mm": spatial_resolution_mm,
		"dispersion_mm_per_nm": med_mm_per_nm,
		"dispersion_nm_per_mm": med_nm_per_mm,
		"delta_lambda_pixel_nm": delta_lambda_pixel,
		"delta_lambda_detector_nm": delta_lambda_detector,
		"delta_lambda_grating_nm": delta_lambda_grating,
		"delta_lambda_combined_nm": delta_lambda_combined,
		"delta_lambda_combined_min_nm": delta_lambda_combined_min,
		"delta_lambda_combined_max_nm": delta_lambda_combined_max,
		"central_wavelength_nm": mid_wl,
		"incident_length_m1_mm": incident_lengths["incident_length_m1_mm"],
		"incident_length_grating_mm": incident_lengths["incident_length_grating_mm"],
		"incident_length_m2_mm": incident_lengths["incident_length_m2_mm"],
		"incident_length_detector_mm": incident_lengths["incident_length_detector_mm"],
		"grating_order_for_resolution": float(order_abs),
		"grating_illuminated_width_mm": illuminated_width_mm,
		"illuminated_grooves": illuminated_grooves,
		"resolving_power_pixel": resolving_power_pixel,
		"resolving_power_detector": resolving_power_detector,
		"resolving_power_grating": resolving_power_grating,
		"resolving_power_combined": resolving_power_combined,
		"convolution_sigma_nm": convolution_sigma_nm,
		"unique_wavelength_hits": float(len(chief_samples)),
		"wavefront_curvature_radius_mm": wf_radius_mm,
		"wavefront_circle_center_x_mm": wf_circle_center_x_mm,
		"wavefront_circle_center_y_mm": wf_circle_center_y_mm,
		"focus_fit_slope_mm_per_mm": focus_fit_slope,
		"focus_fit_intercept_mm": focus_fit_intercept,
		"focus_fit_mean_distance_mm": focus_fit_mean_distance,
		"detector_forward_toward_m2_mm": detector_forward_toward_m2_mm,
		"detector_backward_away_m2_mm": detector_backward_away_m2_mm,
		"detector_rotation_adjust_deg": detector_rotation_adjust_deg,
		"detector_hist_bin_width_um": DETECTOR_HIST_BIN_WIDTH_UM,
		"detector_hist_peak_fwhm_median_mm": hist_fwhm_median_mm,
		"detector_hist_peak_fwhm_median_nm": hist_fwhm_median_nm,
		"detector_hist_peak_fwhm_max_mm": hist_fwhm_max_mm,
		"detector_hist_peak_fwhm_max_wavelength_nm": hist_fwhm_max_wl,
		"wavefront_focal_spot_diameter_median_mm": wf_spot_diam_median_mm,
		"wavefront_focal_spot_diameter_max_mm": wf_spot_diam_max_mm,
		"wavefront_focal_spot_diameter_max_wavelength_nm": wf_spot_diam_max_wl,
		"wavefront_focal_spot_fwhm_median_mm": wf_spot_fwhm_median_mm,
	}


def plot_wavelength_vs_position(
	filepath: str,
	detector: LinearDetector,
	rows_override: Optional[Sequence[Tuple[float, float, float]]] = None,
	rows_are_side_zero: bool = False,
) -> List[Tuple[float, float, float]]:
	if rows_override is None:
		rows = strongest_position_per_wavelength(detector)
	else:
		rows = list(rows_override)
	fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160)
	fig.patch.set_facecolor("#ffffff")
	ax.set_facecolor("#ffffff")
	ax.set_title("Wavelength vs Detector Position", fontsize=12, color="#111827")
	ax.set_xlabel("Wavelength (nm)", fontsize=10, color="#374151")
	ax.set_ylabel("Detector position (mm)", fontsize=10, color="#374151")
	ax.xaxis.set_major_locator(MultipleLocator(50.0))
	ax.xaxis.set_minor_locator(MultipleLocator(10.0))
	ax.yaxis.set_major_locator(MultipleLocator(5.0))
	ax.yaxis.set_minor_locator(MultipleLocator(1.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)
	if not rows:
		ax.text(0.5, 0.5, "No detector hits", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return rows

	wls = [r[0] for r in rows]
	pos = [r[1] for r in rows]
	if rows_are_side_zero:
		pos_side_zero = list(pos)
	else:
		pos_side_zero = [detector.ruler_value_mm(p) for p in pos]
	intens = [r[2] for r in rows]
	peak = max(intens) if intens else 1.0
	sizes = [18.0 + 34.0 * (i / peak if peak > EPS else 0.0) for i in intens]
	colors = [wavelength_to_rgba(wl, alpha=0.92) for wl in wls]
	ax.plot(wls, pos_side_zero, color="#1d4ed8", linewidth=1.8, alpha=0.75, zorder=2)
	ax.scatter(wls, pos_side_zero, s=sizes, c=colors, edgecolors="#1f2937", linewidths=0.35, zorder=3)

	if len(wls) == 1:
		ax.text(
			0.02,
			0.96,
			"Only one wavelength reached the detector in this range.",
			transform=ax.transAxes,
			ha="left",
			va="top",
			fontsize=8.2,
			color="#334155",
			bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", alpha=0.92),
		)
		ax.xaxis.set_major_locator(MultipleLocator(5.0))
		ax.xaxis.set_minor_locator(MultipleLocator(1.0))

	n = len(wls)
	x_mean = sum(wls) / n
	y_mean = sum(pos_side_zero) / n
	var_x = sum((x - x_mean) * (x - x_mean) for x in wls)
	if var_x > EPS:
		slope_mm_per_nm = sum((x - x_mean) * (y - y_mean) for x, y in zip(wls, pos_side_zero)) / var_x
		intercept_mm = y_mean - slope_mm_per_nm * x_mean
		fit_y = [slope_mm_per_nm * x + intercept_mm for x in wls]
		sse = sum((y - yhat) * (y - yhat) for y, yhat in zip(pos_side_zero, fit_y))
		sst = sum((y - y_mean) * (y - y_mean) for y in pos_side_zero)
		r_squared = 1.0 - (sse / sst) if sst > EPS else 1.0
		ax.plot(wls, fit_y, color="#b45309", linewidth=1.7, linestyle="--", zorder=4, label="Linear fit")
		nm_per_mm = (1.0 / abs(slope_mm_per_nm)) if abs(slope_mm_per_nm) > EPS else 0.0
		ax.text(
			0.02,
			0.96,
			f"Fit slope: {slope_mm_per_nm:.6f} mm/nm\n"
			f"Linear dispersion: {nm_per_mm:.6f} nm/mm\n"
			f"R^2: {r_squared:.8f}",
			transform=ax.transAxes,
			ha="left",
			va="top",
			fontsize=8.2,
			color="#7c2d12",
			bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#fed7aa", alpha=0.92),
			zorder=5,
		)
		ax.legend(frameon=False, fontsize=7.5, loc="lower right")

	u_min, u_max = detector.u_bounds()
	if len(wls) == 1:
		x_pad = 5.0
		ax.set_xlim(wls[0] - x_pad, wls[0] + x_pad)
	else:
		x_span = max(EPS, max(wls) - min(wls))
		x_pad = max(1.0, 0.04 * x_span)
		ax.set_xlim(min(wls) - x_pad, max(wls) + x_pad)
	ax.set_ylim(detector.ruler_value_mm(u_max) - 0.5, detector.ruler_value_mm(u_min) + 0.5)
	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)
	if rows_are_side_zero:
		return [(wl, p, inten) for wl, p, inten in rows]
	return [(wl, detector.ruler_value_mm(p), inten) for wl, p, inten in rows]


def build_wavelength_position_rows_from_scan(scan_rows: Sequence[Dict[str, float]]) -> List[Tuple[float, float, float]]:
	rows: List[Tuple[float, float, float]] = []
	for row in scan_rows:
		wl = row.get("wavelength_nm", float("nan"))
		pos = row.get("hist_peak_center_side_zero_mm", float("nan"))
		inten = row.get("detected_power", 0.0)
		if wl != wl or pos != pos:
			continue
		rows.append((wl, pos, max(0.0, inten)))
	return rows


def generate_sensitivity_scan(
	min_wl_nm: float,
	max_wl_nm: float,
	step_nm: float,
) -> List[Dict[str, float]]:
	rows: List[Dict[str, float]] = []
	if step_nm <= 0.0 or max_wl_nm < min_wl_nm:
		return rows

	_, elements_scan, detectors_scan, _ = build_spectrometer_scene()
	detector_scan = detectors_scan[0]
	count = int(floor((max_wl_nm - min_wl_nm) / step_nm)) + 1
	for i in range(count):
		wl = min_wl_nm + i * step_nm
		src = DirectedSource(
			id="src-sensitivity",
			position=(X_S_MM, 0.0),
			rotation_deg=SOURCE_ROTATION_DEG,
			angular_width_deg=THETA_DIVERGENCE_DEG,
			ray_count=SOURCE_RAY_COUNT,
			wavelength_nm=wl,
			power=1.0,
		)
		emitted = sum(ray.intensity for ray in src.emit())
		detector_scan.hits.clear()
		trace(sources=[src], elements=elements_scan, max_bounces=8, intensity_cutoff=1e-5)
		detected = sum(hit["intensity"] for hit in detector_scan.hits)
		sensitivity = 100.0 * (detected / emitted) if emitted > EPS else 0.0
		rows.append(
			{
				"wavelength_nm": wl,
				"incident_power": emitted,
				"detected_power": detected,
				"sensitivity_percent": sensitivity,
			}
		)
	return rows


def plot_sensitivity(filepath: str, rows: Sequence[Dict[str, float]], sigma_nm: float = 0.0) -> None:
	fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160)
	fig.patch.set_facecolor("#ffffff")
	ax.set_facecolor("#ffffff")
	ax.set_title("Spectrometer Sensitivity (200-1000 nm)", fontsize=12, color="#111827")
	ax.set_xlabel("Wavelength (nm)", fontsize=10, color="#374151")
	ax.set_ylabel("Sensitivity (%)", fontsize=10, color="#374151")
	ax.xaxis.set_major_locator(MultipleLocator(100.0))
	ax.xaxis.set_minor_locator(MultipleLocator(20.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)

	if not rows:
		ax.text(0.5, 0.5, "No sensitivity data", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	wls = [r["wavelength_nm"] for r in rows]
	vals = [r["sensitivity_percent"] for r in rows]
	conv = gaussian_smooth_nonuniform(wls, vals, sigma_nm)
	ax.plot(wls, vals, color="#1d4ed8", linewidth=1.4, alpha=0.75, label="Raw sensitivity", zorder=3)
	if sigma_nm > EPS:
		ax.plot(
			wls,
			conv,
			color="#d97706",
			linewidth=2.0,
			linestyle=":",
			label=f"Post-processed with diffraction (sigma={sigma_nm:.3f} nm)",
			zorder=4,
		)
	ax.set_xlim(min(wls), max(wls))
	y_max = max(max(vals), max(conv) if conv else 0.0)
	ax.set_ylim(0.0, max(1.0, y_max * 1.1))
	ax.legend(frameon=False, fontsize=8, loc="upper right")
	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def build_detector_calibration_rows(detector: LinearDetector, source_spectrum_csv: str) -> List[Dict[str, float]]:
	if not detector.hits:
		return []
	curve = SpectrumCurve.from_csv(source_spectrum_csv, "wavelength_nm", "intensity")
	grouped: Dict[float, List[Dict[str, float]]] = {}
	for hit in detector.hits:
		wl_key = round(hit["wavelength_nm"], 6)
		grouped.setdefault(wl_key, []).append(hit)

	rows: List[Dict[str, float]] = []
	for wl in sorted(grouped.keys()):
		hits = grouped[wl]
		primary = max(hits, key=lambda h: h["intensity"])
		detector_signal = primary["intensity"]
		source_signal = curve.value(wl)
		gain = source_signal / detector_signal if detector_signal > EPS else 0.0
		rows.append(
			{
				"wavelength_nm": wl,
				"detector_position_mm": primary["position_mm"],
				"source_intensity": source_signal,
				"detector_intensity": detector_signal,
				"calibration_gain": gain,
			}
		)
	return rows


def write_detector_calibration_csv(filepath: str, rows: Sequence[Dict[str, float]]) -> None:
	fieldnames = [
		"wavelength_nm",
		"detector_position_mm",
		"source_intensity",
		"detector_intensity",
		"calibration_gain",
	]
	with open(filepath, "w", encoding="utf-8", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		for row in rows:
			writer.writerow(
				{
					"wavelength_nm": f"{row['wavelength_nm']:.6f}",
					"detector_position_mm": f"{row['detector_position_mm']:.6f}",
					"source_intensity": f"{row['source_intensity']:.8f}",
					"detector_intensity": f"{row['detector_intensity']:.8f}",
					"calibration_gain": f"{row['calibration_gain']:.8f}",
				}
			)


def plot_detector_calibration(filepath: str, rows: Sequence[Dict[str, float]], detector: LinearDetector) -> None:
	fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160)
	fig.patch.set_facecolor("#ffffff")
	ax.set_facecolor("#ffffff")
	ax.set_title("Detector Calibration Gain vs Position", fontsize=12, color="#111827")
	ax.set_xlabel("Detector position (mm, side-zero)", fontsize=10, color="#374151")
	ax.set_ylabel("Calibration gain", fontsize=10, color="#374151")
	ax.xaxis.set_major_locator(MultipleLocator(5.0))
	ax.xaxis.set_minor_locator(MultipleLocator(1.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)

	if not rows:
		ax.text(0.5, 0.5, "No calibration data", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	u_min, u_max = detector.u_bounds()
	sorted_rows = sorted(rows, key=lambda r: r["detector_position_mm"])
	positions = [r["detector_position_mm"] for r in sorted_rows]
	positions_side_zero = [detector.ruler_value_mm(p) for p in positions]
	gains = [r["calibration_gain"] for r in sorted_rows]
	colors = [wavelength_to_rgba(r["wavelength_nm"], alpha=0.95) for r in sorted_rows]
	ax.plot(positions_side_zero, gains, color="#1d4ed8", linewidth=1.7, alpha=0.85, zorder=2)
	ax.scatter(positions_side_zero, gains, c=colors, s=26, edgecolors="#1f2937", linewidths=0.3, zorder=3)
	x_min = detector.ruler_value_mm(u_min)
	x_max = detector.ruler_value_mm(u_max)
	ax.set_xlim(min(x_min, x_max), max(x_min, x_max))
	ax.set_ylim(0.0, max(gains) * 1.1 if gains else 1.0)
	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def plot_spectrum_overlap(
	filepath: str,
	detector: LinearDetector,
	source_spectrum_csv: str,
	calibration_csv: Optional[str] = None,
	title: str = "Source vs Detector Spectrum Overlap",
) -> None:
	fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160)
	fig.patch.set_facecolor("#ffffff")
	ax.set_facecolor("#ffffff")
	ax.set_title(title, fontsize=12, color="#111827")
	ax.set_xlabel("Wavelength (nm)", fontsize=10, color="#374151")
	ax.set_ylabel("Normalized intensity", fontsize=10, color="#374151")
	ax.xaxis.set_major_locator(MultipleLocator(50.0))
	ax.xaxis.set_minor_locator(MultipleLocator(10.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)

	if not detector.hits:
		ax.text(0.5, 0.5, "No detector hits", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	source_curve = SpectrumCurve.from_csv(source_spectrum_csv, "wavelength_nm", "intensity")
	hit_bins: Dict[float, float] = {}
	for hit in detector.hits:
		wl = round(hit["wavelength_nm"], 6)
		hit_bins[wl] = hit_bins.get(wl, 0.0) + hit["intensity"]

	if not hit_bins:
		ax.text(0.5, 0.5, "No detector spectral bins", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	wls = sorted(hit_bins.keys())
	det_vals = [hit_bins[wl] for wl in wls]
	det_peak = max(det_vals)
	det_norm = [v / det_peak if det_peak > EPS else 0.0 for v in det_vals]
	src_vals = [source_curve.value(wl) for wl in wls]
	src_peak = max(src_vals) if src_vals else 1.0
	src_norm = [v / src_peak if src_peak > EPS else 0.0 for v in src_vals]

	ax.plot(wls, src_norm, color="#0f766e", linewidth=2.1, label="Input spectrum (normalized)", zorder=3)
	ax.plot(wls, det_norm, color="#1d4ed8", linewidth=2.0, label="Detector pattern uncorrected (peak=1)", zorder=4)

	if calibration_csv is not None:
		gain_curve = SpectrumCurve.from_csv(calibration_csv, "wavelength_nm", "calibration_gain")
		corrected_vals = [hit_bins[wl] * max(0.0, gain_curve.value(wl)) for wl in wls]
		corr_peak = max(corrected_vals) if corrected_vals else 0.0
		corr_norm = [v / corr_peak if corr_peak > EPS else 0.0 for v in corrected_vals]
		ax.plot(
			wls,
			corr_norm,
			color="#d97706",
			linewidth=1.9,
			linestyle=":",
			label="Detector pattern corrected",
			zorder=5,
		)
		ax.fill_between(wls, src_norm, corr_norm, color="#fde68a", alpha=0.18, zorder=1)
	else:
		ax.fill_between(wls, src_norm, det_norm, color="#93c5fd", alpha=0.22, zorder=1)
	if len(wls) == 1:
		ax.set_xlim(wls[0] - 5.0, wls[0] + 5.0)
		ax.text(
			0.02,
			0.96,
			"Only one wavelength reached detector bins in this run.",
			transform=ax.transAxes,
			ha="left",
			va="top",
			fontsize=8.1,
			color="#334155",
			bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", alpha=0.92),
		)
	else:
		ax.set_xlim(min(wls), max(wls))
	ax.set_ylim(0.0, 1.1)
	ax.legend(frameon=False, fontsize=8, loc="upper right")
	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def build_detector_hits_from_spectral_calibration(
	calibration_csv: str,
	source_spectrum_csv: str,
	template_detector: LinearDetector,
) -> LinearDetector:
	curve = SpectrumCurve.from_csv(source_spectrum_csv, "wavelength_nm", "intensity")
	modeled = LinearDetector(
		id=f"{template_detector.id}-SPECTRALTEST",
		position=template_detector.position,
		rotation_deg=template_detector.rotation_deg,
		width_mm=template_detector.width_mm,
		active_u_min_mm=template_detector.active_u_min_mm,
		active_u_max_mm=template_detector.active_u_max_mm,
	)
	tangent = modeled.tangent()

	with open(calibration_csv, "r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			try:
				wl = float(row.get("wavelength_nm", "nan"))
				pos = float(row.get("detector_position_mm", "nan"))
				gain = float(row.get("calibration_gain", "nan"))
			except (TypeError, ValueError):
				continue
			if gain <= EPS:
				continue
			if not modeled.contains_u(pos):
				continue
			source_intensity = curve.value(wl)
			detector_intensity = source_intensity / gain
			hit_point = v_add(modeled.position, v_scale(tangent, pos))
			modeled.hits.append(
				{
					"position_mm": pos,
					"x_mm": hit_point[0],
					"y_mm": hit_point[1],
					"wavelength_nm": wl,
					"intensity": detector_intensity,
				}
			)
	return modeled


def print_spectrometer_performance_report(stats: Dict[str, float]) -> None:
	print("Spectrometer Performance")
	print("=" * 72)
	print(f"Input brightness (normalized): {stats['input_brightness_norm']:.3f}")
	print(
		f"Detected brightness on sensor (normalized): {stats['detected_brightness_norm']:.6f} "
		f"({stats['throughput_percent']:.3f}% throughput)"
	)
	print(
		"Incident lengths (mm): "
		f"M1={stats['incident_length_m1_mm']:.6f}, "
		f"Grating={stats['incident_length_grating_mm']:.6f}, "
		f"M2={stats['incident_length_m2_mm']:.6f}, "
		f"Detector={stats['incident_length_detector_mm']:.6f}"
	)
	print(f"Median linear dispersion: {stats['dispersion_mm_per_nm']:.6f} mm/nm")
	print(f"Median inverse dispersion: {stats['dispersion_nm_per_mm']:.6f} nm/mm")
	print(
		f"Pixel-limited spectral resolution: delta_lambda ~ {stats['delta_lambda_pixel_nm']:.6f} nm "
		f"(pixel_width / median_linear_dispersion; pixel={stats['resolution_spatial_mm']:.3f} mm)"
	)
	print(
		f"Detector-observed spectral resolution: delta_lambda ~ {stats['delta_lambda_detector_nm']:.6f} nm "
		f"(from traced spot width on detector)"
	)
	print(
		f"Grating-aperture-limited resolution: delta_lambda ~ {stats['delta_lambda_grating_nm']:.6f} nm "
		f"(m={int(stats['grating_order_for_resolution'])}, N~{stats['illuminated_grooves']:.1f} grooves)"
	)
	print(
		f"Combined spectral resolution (detector-observed + grating quadrature): delta_lambda ~ {stats['delta_lambda_combined_nm']:.6f} nm"
	)
	print(
		f"Combined resolution span across scan: {stats['delta_lambda_combined_min_nm']:.6f} to "
		f"{stats['delta_lambda_combined_max_nm']:.6f} nm"
	)
	print(
		f"Resolving power at {stats['central_wavelength_nm']:.3f} nm: "
		f"R_pixel ~ {stats['resolving_power_pixel']:.3f}, "
		f"R_detector ~ {stats['resolving_power_detector']:.3f}, "
		f"R_grating ~ {stats['resolving_power_grating']:.3f}, "
		f"R_combined ~ {stats['resolving_power_combined']:.3f}"
	)
	print(
		f"Post-processing convolution sigma (instrument-response estimate): {stats['convolution_sigma_nm']:.6f} nm"
	)
	print(
		f"Focal-plane circle-fit radius: {stats['wavefront_curvature_radius_mm']:.6f} mm"
	)
	print(
		f"Circle-fit center: x={stats['wavefront_circle_center_x_mm']:.6f} mm, "
		f"y={stats['wavefront_circle_center_y_mm']:.6f} mm"
	)
	print(
		f"Focus-line fit: slope={stats['focus_fit_slope_mm_per_mm']:.6f} mm/mm, "
		f"intercept={stats['focus_fit_intercept_mm']:.6f} mm"
	)
	print(
		f"Detector adjustment estimate: forward (toward M2) ~ {stats['detector_forward_toward_m2_mm']:.6f} mm, "
		f"backward (away) ~ {stats['detector_backward_away_m2_mm']:.6f} mm, "
		f"rotation delta ~ {stats['detector_rotation_adjust_deg']:.6f} deg"
	)
	print(
		f"Detector histogram peak width (bin={stats['detector_hist_bin_width_um']:.3f} um): "
		f"median FWHM={stats['detector_hist_peak_fwhm_median_mm'] * 1e3:.3f} um "
		f"(~{stats['detector_hist_peak_fwhm_median_nm']:.6f} nm)"
	)
	print(
		f"Largest histogram peak FWHM={stats['detector_hist_peak_fwhm_max_mm'] * 1e3:.3f} um "
		f"at {stats['detector_hist_peak_fwhm_max_wavelength_nm']:.2f} nm"
	)
	print(
		f"Wavefront focal-spot diameter (probe->focus, detector-independent): "
		f"median={stats['wavefront_focal_spot_diameter_median_mm'] * 1e3:.3f} um, "
		f"max={stats['wavefront_focal_spot_diameter_max_mm'] * 1e3:.3f} um "
		f"at {stats['wavefront_focal_spot_diameter_max_wavelength_nm']:.2f} nm"
	)
	print(
		f"Wavefront focal-spot FWHM median: {stats['wavefront_focal_spot_fwhm_median_mm'] * 1e3:.3f} um"
	)
	print(f"Unique wavelength hits used in estimate: {int(stats['unique_wavelength_hits'])}")
	print()


def plot_wavefront_geometry(filepath: str, scan_rows: Sequence[Dict[str, float]]) -> None:
	fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160)
	fig.patch.set_facecolor("#ffffff")
	ax.set_facecolor("#ffffff")
	ax.set_title("Wavefront Probe: Signed Focal-Plane Offset", fontsize=12, color="#111827")
	ax.set_xlabel("Probe coordinate (detector side-zero, mm)", fontsize=10, color="#374151")
	ax.set_ylabel("Signed focal-plane offset from detector (mm)", fontsize=10, color="#374151")
	ax.xaxis.set_major_locator(MultipleLocator(5.0))
	ax.xaxis.set_minor_locator(MultipleLocator(1.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)
	ax.axhline(0.0, color="#7f1d1d", linewidth=1.0, linestyle="-.", alpha=0.85, zorder=1)

	samples = [
		(
			r.get("wavefront_probe_side_zero_mm", float("nan")),
			r.get("wavefront_focus_plane_offset_mm", float("nan")),
			r["wavelength_nm"],
		)
		for r in scan_rows
		if not (r.get("wavefront_probe_side_zero_mm", float("nan")) != r.get("wavefront_probe_side_zero_mm", float("nan")))
		and not (r.get("wavefront_focus_plane_offset_mm", float("nan")) != r.get("wavefront_focus_plane_offset_mm", float("nan")))
	]
	if not samples:
		ax.text(0.5, 0.5, "No wavefront probe data", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	samples.sort(key=lambda s: s[0])
	xs = [s[0] for s in samples]
	ys = [s[1] for s in samples]
	n = len(xs)
	x_mean = sum(xs) / n
	y_mean = sum(ys) / n
	var_x = sum((x - x_mean) * (x - x_mean) for x in xs)
	if var_x > EPS:
		slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / var_x
	else:
		slope = 0.0
	intercept = y_mean - slope * x_mean
	fit = [slope * x + intercept for x in xs]
	residual_mm = [y - yhat for y, yhat in zip(ys, fit)]
	abs_residual_mm = [abs(r) for r in residual_mm]
	max_abs_dev = max(max(abs_residual_mm), EPS)
	deviation_pct = [100.0 * d / max_abs_dev for d in abs_residual_mm]
	rms_dev = sqrt(sum(r * r for r in residual_mm) / max(1, len(residual_mm)))
	forward_toward_m2_mm = max(0.0, y_mean)
	backward_away_m2_mm = max(0.0, -y_mean)
	rotation_adjust_deg = -degrees(atan2(slope, 1.0))

	abs_offset_mm = [abs(y) for y in ys]
	point_scatter = ax.scatter(
		xs,
		ys,
		s=24,
		c=abs_offset_mm,
		cmap="magma",
		edgecolors="#1f2937",
		linewidths=0.25,
		zorder=3,
	)
	ax.plot(xs, ys, color="#1d4ed8", linewidth=1.0, alpha=0.35, zorder=2)
	ax.plot(xs, fit, color="#b45309", linewidth=1.8, linestyle="--", zorder=4, label="Best-fit focus distance")
	cbar = fig.colorbar(point_scatter, ax=ax, pad=0.01)
	cbar.set_label("Absolute focal-plane offset from detector (mm)", fontsize=8.5)
	ax.text(
		0.02,
		0.96,
		f"Fit slope: {slope:.6f} mm/mm\n"
		f"Mean offset: {y_mean:.6f} mm\n"
		f"RMS deviation: {rms_dev:.6f} mm\n"
		f"Max deviation: {max_abs_dev:.6f} mm\n"
		f"Shift toward M2: {forward_toward_m2_mm:.6f} mm\n"
		f"Shift away from M2: {backward_away_m2_mm:.6f} mm\n"
		f"Rotation delta: {rotation_adjust_deg:.6f} deg",
		transform=ax.transAxes,
		ha="left",
		va="top",
		fontsize=8,
		color="#334155",
		bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cbd5e1", alpha=0.9),
	)
	ax.legend(frameon=False, fontsize=8, loc="upper right")
	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def plot_wavefront_focal_spot_vs_wavelength(filepath: str, scan_rows: Sequence[Dict[str, float]]) -> None:
	fig, ax = plt.subplots(figsize=(8.4, 4.5), dpi=160)
	fig.patch.set_facecolor("#ffffff")
	ax.set_facecolor("#ffffff")
	ax.set_title("Wavefront Focal Spot Width vs Wavelength", fontsize=12, color="#111827")
	ax.set_xlabel("Wavelength (nm)", fontsize=10, color="#374151")
	ax.set_ylabel("Spot width (um)", fontsize=10, color="#374151")
	ax.xaxis.set_major_locator(MultipleLocator(50.0))
	ax.xaxis.set_minor_locator(MultipleLocator(10.0))
	ax.grid(which="major", color="#cbd5e1", linewidth=0.8)
	ax.grid(which="minor", color="#e2e8f0", linewidth=0.45)

	rows = [
		(
			r.get("wavelength_nm", float("nan")),
			r.get("wavefront_focal_spot_diameter_mm", float("nan")),
			r.get("wavefront_focal_spot_fwhm_mm", float("nan")),
		)
		for r in scan_rows
		if not (r.get("wavelength_nm", float("nan")) != r.get("wavelength_nm", float("nan")))
		and not (r.get("wavefront_focal_spot_diameter_mm", float("nan")) != r.get("wavefront_focal_spot_diameter_mm", float("nan")))
	]
	if not rows:
		ax.text(0.5, 0.5, "No wavefront focal spot data", ha="center", va="center", transform=ax.transAxes)
		fig.tight_layout()
		fig.savefig(filepath, bbox_inches="tight")
		plt.close(fig)
		return

	rows.sort(key=lambda t: t[0])
	wls = [r[0] for r in rows]
	diameter_um = [1e3 * r[1] for r in rows]
	fwhm_rows = [(wl, fwhm) for wl, _, fwhm in rows if not (fwhm != fwhm)]

	ax.plot(wls, diameter_um, color="#1d4ed8", linewidth=1.8, alpha=0.88, zorder=2, label="Diameter")
	ax.scatter(wls, diameter_um, s=17, color="#60a5fa", edgecolors="#1f2937", linewidths=0.25, zorder=3)

	if fwhm_rows:
		fwhm_wls = [x[0] for x in fwhm_rows]
		fwhm_um = [1e3 * x[1] for x in fwhm_rows]
		ax.plot(fwhm_wls, fwhm_um, color="#b45309", linewidth=1.6, alpha=0.90, linestyle="--", zorder=4, label="FWHM")
		ax.scatter(fwhm_wls, fwhm_um, s=15, color="#fdba74", edgecolors="#7c2d12", linewidths=0.25, zorder=5)

	x_span = max(EPS, max(wls) - min(wls))
	x_pad = max(1.0, 0.03 * x_span)
	ax.set_xlim(min(wls) - x_pad, max(wls) + x_pad)

	all_y = diameter_um + ([1e3 * x[1] for x in fwhm_rows] if fwhm_rows else [])
	y_max = max(all_y) if all_y else 1.0
	detector_ref_um = max(0.0, DETECTOR_PIXEL_WIDTH_UM)
	if detector_ref_um > EPS:
		ax.axhline(
			detector_ref_um,
			color="#7c3aed",
			linewidth=1.2,
			linestyle=":",
			zorder=1,
			label=f"Detector width ({detector_ref_um:.1f} um)",
		)
		y_max = max(y_max, detector_ref_um)
	ax.set_ylim(0.0, y_max * 1.12 if y_max > 0.0 else 1.0)

	ax.text(
		0.02,
		0.96,
		f"Samples: {len(rows)} wavelengths\n"
		f"Median diameter: {median(diameter_um):.3f} um\n"
		f"Max diameter: {max(diameter_um):.3f} um\n"
		f"Detector width reference: {detector_ref_um:.3f} um",
		transform=ax.transAxes,
		ha="left",
		va="top",
		fontsize=8.0,
		color="#334155",
		bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cbd5e1", alpha=0.92),
	)
	ax.legend(frameon=False, fontsize=8, loc="upper right")
	fig.tight_layout()
	fig.savefig(filepath, bbox_inches="tight")
	plt.close(fig)


def write_results_report(
	filepath: str,
	stats: Dict[str, float],
	wavelength_position_rows: Sequence[Tuple[float, float, float]],
	sensitivity_rows: Sequence[Dict[str, float]],
	wavefront_spot_rows: Sequence[Dict[str, float]],
) -> None:
	lines: List[str] = []
	exposed_min_mm = float("nan")
	exposed_max_mm = float("nan")
	exposed_span_mm = float("nan")
	if wavelength_position_rows:
		positions = [p for _, p, _ in wavelength_position_rows]
		exposed_min_mm = min(positions)
		exposed_max_mm = max(positions)
		exposed_span_mm = exposed_max_mm - exposed_min_mm
	lines.append("Spectrometer Results")
	lines.append("=" * 72)
	lines.append(f"Throughput percent: {stats['throughput_percent']:.6f}")
	lines.append(f"Incident length on M1 (mm): {stats['incident_length_m1_mm']:.9f}")
	lines.append(f"Incident length on grating (mm): {stats['incident_length_grating_mm']:.9f}")
	lines.append(f"Incident length on M2 (mm): {stats['incident_length_m2_mm']:.9f}")
	lines.append(f"Incident length on detector (mm): {stats['incident_length_detector_mm']:.9f}")
	lines.append(f"Median dispersion (mm/nm): {stats['dispersion_mm_per_nm']:.9f}")
	lines.append(f"Median inverse dispersion (nm/mm): {stats['dispersion_nm_per_mm']:.9f}")
	lines.append(f"Central wavelength (nm): {stats['central_wavelength_nm']:.6f}")
	lines.append(f"Pixel-limited delta_lambda (nm): {stats['delta_lambda_pixel_nm']:.9f}")
	lines.append(f"Detector-observed delta_lambda (nm): {stats['delta_lambda_detector_nm']:.9f}")
	lines.append(f"Grating-limited delta_lambda (nm): {stats['delta_lambda_grating_nm']:.9f}")
	lines.append(f"Combined delta_lambda (nm): {stats['delta_lambda_combined_nm']:.9f}")
	lines.append(f"Combined delta_lambda min (nm): {stats['delta_lambda_combined_min_nm']:.9f}")
	lines.append(f"Combined delta_lambda max (nm): {stats['delta_lambda_combined_max_nm']:.9f}")
	lines.append(f"Grating order for resolution: {stats['grating_order_for_resolution']:.0f}")
	lines.append(f"Grating illuminated width (mm): {stats['grating_illuminated_width_mm']:.9f}")
	lines.append(f"Illuminated grooves N: {stats['illuminated_grooves']:.3f}")
	lines.append(f"R_pixel: {stats['resolving_power_pixel']:.6f}")
	lines.append(f"R_detector: {stats['resolving_power_detector']:.6f}")
	lines.append(f"R_grating: {stats['resolving_power_grating']:.6f}")
	lines.append(f"R_combined: {stats['resolving_power_combined']:.6f}")
	lines.append(f"Convolution sigma (nm): {stats['convolution_sigma_nm']:.9f}")
	lines.append(f"Focal-plane circle-fit radius (mm): {stats['wavefront_curvature_radius_mm']:.9f}")
	lines.append(f"Focal-plane circle-fit center x (mm): {stats['wavefront_circle_center_x_mm']:.9f}")
	lines.append(f"Focal-plane circle-fit center y (mm): {stats['wavefront_circle_center_y_mm']:.9f}")
	lines.append(f"Focus fit slope (mm/mm): {stats['focus_fit_slope_mm_per_mm']:.9f}")
	lines.append(f"Focus fit intercept (mm): {stats['focus_fit_intercept_mm']:.9f}")
	lines.append(f"Detector forward toward M2 (mm): {stats['detector_forward_toward_m2_mm']:.9f}")
	lines.append(f"Detector backward away from M2 (mm): {stats['detector_backward_away_m2_mm']:.9f}")
	lines.append(f"Detector rotation adjustment (deg): {stats['detector_rotation_adjust_deg']:.9f}")
	lines.append(f"Detector histogram bin width (um): {stats['detector_hist_bin_width_um']:.9f}")
	lines.append(f"Detector histogram median peak FWHM (mm): {stats['detector_hist_peak_fwhm_median_mm']:.9f}")
	lines.append(f"Detector histogram median peak FWHM (nm): {stats['detector_hist_peak_fwhm_median_nm']:.9f}")
	lines.append(f"Detector histogram max peak FWHM (mm): {stats['detector_hist_peak_fwhm_max_mm']:.9f}")
	lines.append(f"Detector histogram max peak FWHM wavelength (nm): {stats['detector_hist_peak_fwhm_max_wavelength_nm']:.9f}")
	lines.append(f"Wavefront focal-spot diameter median (mm): {stats['wavefront_focal_spot_diameter_median_mm']:.9f}")
	lines.append(f"Wavefront focal-spot diameter max (mm): {stats['wavefront_focal_spot_diameter_max_mm']:.9f}")
	lines.append(f"Wavefront focal-spot diameter max wavelength (nm): {stats['wavefront_focal_spot_diameter_max_wavelength_nm']:.9f}")
	lines.append(f"Wavefront focal-spot FWHM median (mm): {stats['wavefront_focal_spot_fwhm_median_mm']:.9f}")
	lines.append(f"Detector exposed min position (mm, side-zero): {exposed_min_mm:.9f}")
	lines.append(f"Detector exposed max position (mm, side-zero): {exposed_max_mm:.9f}")
	lines.append(f"Detector exposed span (mm, side-zero): {exposed_span_mm:.9f}")

	lines.append("")
	lines.append("Wavelength_vs_DetectorPosition")
	lines.append("wavelength_nm,detector_position_mm,intensity")
	for wl, pos, inten in wavelength_position_rows:
		lines.append(f"{wl:.6f},{pos:.6f},{inten:.9f}")

	lines.append("")
	lines.append("SensitivityScan")
	lines.append("wavelength_nm,incident_power,detected_power,sensitivity_percent")
	if sensitivity_rows:
		for row in sensitivity_rows:
			lines.append(
				f"{row['wavelength_nm']:.6f},{row['incident_power']:.9f},{row['detected_power']:.9f},"
				f"{row['sensitivity_percent']:.9f}"
			)

	lines.append("")
	lines.append("WavefrontProbe")
	lines.append(
		"wavelength_nm,wavefront_u_mm,wavefront_probe_side_zero_mm,wavefront_focus_distance_mm,wavefront_focus_plane_offset_mm,"
		"wavefront_theta_deg,chief_u_mm,chief_theta_deg,spot_sigma_mm,spot_fwhm_mm,hist_peak_center_side_zero_mm,hist_peak_fwhm_mm,"
		"wavefront_focal_spot_diameter_mm,wavefront_focal_spot_fwhm_mm"
	)
	for row in sensitivity_rows:
		wf_u = row.get("wavefront_u_mm", float("nan"))
		wf_side = row.get("wavefront_probe_side_zero_mm", float("nan"))
		wf_focus = row.get("wavefront_focus_distance_mm", float("nan"))
		wf_focus_off = row.get("wavefront_focus_plane_offset_mm", float("nan"))
		wf_theta = row.get("wavefront_theta_deg", float("nan"))
		chief_u = row.get("chief_u_mm", float("nan"))
		chief_theta = row.get("chief_theta_deg", float("nan"))
		spot_sigma = row.get("spot_sigma_mm", float("nan"))
		spot_fwhm = row.get("spot_fwhm_mm", float("nan"))
		hist_peak_center = row.get("hist_peak_center_side_zero_mm", float("nan"))
		hist_peak_fwhm = row.get("hist_peak_fwhm_mm", float("nan"))
		wf_spot_diam = row.get("wavefront_focal_spot_diameter_mm", float("nan"))
		wf_spot_fwhm = row.get("wavefront_focal_spot_fwhm_mm", float("nan"))
		lines.append(
			f"{row['wavelength_nm']:.6f},{wf_u:.9f},{wf_side:.9f},{wf_focus:.9f},{wf_focus_off:.9f},"
			f"{wf_theta:.9f},{chief_u:.9f},{chief_theta:.9f},{spot_sigma:.9f},{spot_fwhm:.9f},{hist_peak_center:.9f},{hist_peak_fwhm:.9f},"
			f"{wf_spot_diam:.9f},{wf_spot_fwhm:.9f}"
		)

	lines.append("")
	lines.append("WavefrontFocalSpotWidths")
	lines.append("wavelength_nm,focal_spot_diameter_mm,focal_spot_fwhm_mm")
	for row in wavefront_spot_rows:
		lines.append(
			f"{row.get('wavelength_nm', float('nan')):.6f},"
			f"{row.get('wavefront_focal_spot_diameter_mm', float('nan')):.9f},"
			f"{row.get('wavefront_focal_spot_fwhm_mm', float('nan')):.9f}"
		)

	with open(filepath, "w", encoding="utf-8") as f:
		f.write("\n".join(lines) + "\n")


def print_detector_report(detectors: Sequence[LinearDetector]) -> None:
	print("Detector Summary")
	print("=" * 72)
	for det in detectors:
		print(f"[{det.id}] hits = {len(det.hits)}")
		if not det.hits:
			continue
		sorted_hits = sorted(det.hits, key=lambda h: (h["wavelength_nm"], h["position_mm"]))
		for h in sorted_hits[:20]:
			print(
				"  "
				f"lambda={h['wavelength_nm']:7.2f} nm | "
				f"det_u={h['position_mm']:8.3f} mm | "
				f"I={h['intensity']:.5f}"
			)
		if len(sorted_hits) > 20:
			print(f"  ... {len(sorted_hits) - 20} more hits")
		print()


def build_spectrometer_scene() -> Tuple[List[RaySource], List[OpticalElement], List[LinearDetector], Dict[str, float]]:
	# All positions and rotations are controlled by top-level user parameters.
	theta_fd = -THETA_F_DEG  # Reflected branch uses flipped sign relative to theta_f.
	d_width = DETECTOR_WIDTH_SCALE * DETECTOR_BASE_WIDTH_MM
	spectrum_csv = str(SOURCE_SPECTRUM_CSV)
	mirror_reflectance_csv = str(MIRROR_REFLECTANCE_CSV)
	grating_eff_csv = str(GRATING_EFFICIENCY_CSV)

	mirror_reflectance = SpectrumCurve.from_csv(mirror_reflectance_csv, "wavelength_nm", "reflectance_pct")
	grating_eff_minus1 = SpectrumCurve.from_csv(grating_eff_csv, "wavelength_nm", "efficiency_pct")
	
	sources = [
		MultiSpectralSource(
			id="src-ms",
			position=(X_S_MM, 0.0),
			rotation_deg=SOURCE_ROTATION_DEG,
			angular_width_deg=THETA_DIVERGENCE_DEG,
			ray_count=SOURCE_RAY_COUNT,
			angular_count=SOURCE_ANGULAR_SAMPLES_PER_WAVELENGTH,
			spectrum_csv=spectrum_csv,
			power=SOURCE_POWER,
		),
	]

	m1 = ConcaveMirror(
		id="M1",
		position=(X_S_MM + L_SC_MM, 0.0),
		axis_deg=-THETA_C_DEG + 180,
		diameter_mm=M1_DIAMETER_MM,
		focal_length_mm=M1_FOCAL_LENGTH_MM,
		reflectivity=M1_REFLECTIVITY,
		reflectance_curve=mirror_reflectance,
	)

	# Central source ray is +x; reflect it on mirror normal at the mirror vertex.
	central_in = (1.0, 0.0)
	vertex_normal = v_scale(m1.axis(), -1.0)
	centerline_dir = reflect(central_in, vertex_normal)

	# Grating center is l_cg away along the reflected central ray.
	grating_pos = (
		m1.position[0] + L_CG_MM * centerline_dir[0],
		m1.position[1] + L_CG_MM * centerline_dir[1],
	)

	# Alpha is the angle between the incident central ray and grating normal.
	incident_angle_deg = degrees(atan2(centerline_dir[1], centerline_dir[0]))
	normal_angle_deg = incident_angle_deg + ALPHA_DEG
	grating_rotation_deg = normal_angle_deg + 90.0
	grating = DiffractionGrating(
		id="G1",
		position=grating_pos,
		rotation_deg=grating_rotation_deg,
		width_mm=GRATING_WIDTH_MM,
		grooves_per_mm=GRATING_GROOVES_PER_MM,
		orders=GRATING_ORDERS,
		efficiency=GRATING_EFFICIENCY,
		efficiency_curve_minus1=grating_eff_minus1,
	)

	# Place the new collimating mirror on the right side of the grating.
	grating_normal_dir = grating.normal()
	if grating_normal_dir[0] < 0.0:
		grating_normal_dir = v_scale(grating_normal_dir, -1.0)
	grating_normal_angle_deg = degrees(atan2(grating_normal_dir[1], grating_normal_dir[0]))
	grating_to_mirror_centerline_deg = grating_normal_angle_deg + THETA_GF_DEG
	grating_to_mirror_centerline_dir = angle_to_dir(grating_to_mirror_centerline_deg)
	m2_position = (
		grating.position[0] + L_GF_MM * grating_to_mirror_centerline_dir[0],
		grating.position[1] + L_GF_MM * grating_to_mirror_centerline_dir[1],
	)
	m2_axis_deg = grating_to_mirror_centerline_deg - THETA_F_DEG + 180
	m2 = ConcaveMirror(
		id="M2",
		position=m2_position,
		axis_deg=m2_axis_deg,
		diameter_mm=M2_DIAMETER_MM,
		focal_length_mm=M2_FOCAL_LENGTH_MM,
		reflectivity=M2_REFLECTIVITY,
		reflectance_curve=mirror_reflectance,
	)

	# Detector center is L_fd from focusing mirror center (M2), with reflected-sign theta_f.
	detector_line_angle_deg = m2.axis_deg + theta_fd
	detector_line_dir = angle_to_dir(detector_line_angle_deg)
	detector_pos = (
		m2.position[0] + L_FD_MM * detector_line_dir[0],
		m2.position[1] + L_FD_MM * detector_line_dir[1],
	)

	# Detector normal is offset from the mirror-detector line by 0.248 degrees.
	detector_normal_angle_deg = detector_line_angle_deg + THETA_D_DEG
	detector_rotation_deg = detector_normal_angle_deg - 90.0 + 180.0

	detector = LinearDetector(
		id="DET1",
		position=detector_pos,
		rotation_deg=detector_rotation_deg,
		width_mm=d_width,
		active_u_min_mm=DETECTOR_ACTIVE_U_MIN_MM,
		active_u_max_mm=DETECTOR_ACTIVE_U_MAX_MM,
	)

	elements: List[OpticalElement] = [m1, grating, m2, detector]
	layout = {
		"x_s": X_S_MM,
		"l_sc": L_SC_MM,
		"theta_c": THETA_C_DEG,
		"l_cg": L_CG_MM,
		"alpha_deg": ALPHA_DEG,
		"l_gf": L_GF_MM,
		"theta_f": THETA_F_DEG,
		"l_fd": L_FD_MM,
		"theta_d": THETA_D_DEG,
	}
	return sources, elements, [detector], layout


def main() -> None:
	for folder in (CSV_DIR, RAY_TRACING_DIR, OPTICAL_SCHEMATIC_DIR, SPECTRAL_TESTING_DIR, SPECTROMETER_STATS_DIR):
		folder.mkdir(parents=True, exist_ok=True)

	sources, elements, detectors, layout = build_spectrometer_scene()
	previous_spectral_calibration_csv = str(PREVIOUS_SPECTRAL_CALIBRATION_CSV)
	active_source_csv = str(SOURCE_SPECTRUM_CSV)
	if SPECTRAL_TEST_ENABLED and USE_PREVIOUS_SPECTRAL_TESTING:
		active_source_csv = str(NEW_SOURCE_SPECTRUM_CSV)
		sources = [
			MultiSpectralSource(
				id="src-spectral-test",
				position=(X_S_MM, 0.0),
				rotation_deg=SOURCE_ROTATION_DEG,
				angular_width_deg=THETA_DIVERGENCE_DEG,
				ray_count=SOURCE_RAY_COUNT,
				angular_count=SOURCE_ANGULAR_SAMPLES_PER_WAVELENGTH,
				spectrum_csv=active_source_csv,
				min_wavelength_nm=SENSITIVITY_WL_MIN_NM,
				max_wavelength_nm=SENSITIVITY_WL_MAX_NM,
				power=SOURCE_POWER,
			)
		]

	print_source_spectrum(sources)
	traced_rays = trace(sources=sources, elements=elements, max_bounces=8, intensity_cutoff=1e-5)
	print_detector_report(detectors)
	performance = summarize_configuration_stats(
		[],
		spatial_resolution_mm=RESOLUTION_SPATIAL_MM,
	)

	out_png = str(RAYTRACE_OUTPUT_PNG)
	out_mono_png = str(RAYTRACE_MONO_OUTPUT_PNG)
	config_png = str(OPTICAL_SCHEMATIC_OUTPUT_PNG)
	calibration_csv = str(DETECTOR_CALIBRATION_CSV)
	output_dir = spectral_output_dir_for_source(active_source_csv)
	output_dir.mkdir(parents=True, exist_ok=True)
	spectral_test_suffix = USE_PREVIOUS_SPECTRAL_TESTING and SPECTRAL_TEST_ENABLED
	source_plot_name = SOURCE_SPECTRALTEST_OUTPUT_FILENAME if spectral_test_suffix else SOURCE_SPECTRUM_OUTPUT_FILENAME
	detector_plot_name = DETECTOR_SPECTRALTEST_OUTPUT_FILENAME if spectral_test_suffix else DETECTOR_OUTPUT_FILENAME
	overlap_plot_name = (
		SPECTRUM_OVERLAP_SPECTRALTEST_OUTPUT_FILENAME if spectral_test_suffix else SPECTRUM_OVERLAP_OUTPUT_FILENAME
	)
	source_plot_png = str(output_dir / source_plot_name)
	detector_plot_png = str(output_dir / detector_plot_name)
	overlap_plot_png = str(output_dir / overlap_plot_name)
	calibration_plot_name = (
		DETECTOR_CALIBRATION_SPECTRALTEST_OUTPUT_FILENAME if spectral_test_suffix else DETECTOR_CALIBRATION_OUTPUT_FILENAME
	)
	calibration_plot_png = str(output_dir / calibration_plot_name)
	config_stats_dir = configuration_stats_output_dir()
	config_stats_dir.mkdir(parents=True, exist_ok=True)
	wavelength_vs_position_png = str(config_stats_dir / WAVELENGTH_VS_POSITION_OUTPUT_FILENAME)
	sensitivity_plot_png = str(config_stats_dir / SENSITIVITY_OUTPUT_FILENAME)
	wavefront_plot_png = str(config_stats_dir / WAVEFRONT_GEOMETRY_OUTPUT_FILENAME)
	wavefront_focal_spot_plot_png = str(config_stats_dir / WAVEFRONT_FOCAL_SPOT_OUTPUT_FILENAME)
	detector_histogram_png = str(config_stats_dir / DETECTOR_HISTOGRAM_OUTPUT_FILENAME)
	results_report_txt = str(config_stats_dir / RESULTS_REPORT_FILENAME)
	if GENERATE_RAYTRACE_IMAGES:
		# Use a synthetic uniform 200-1000 nm source for visualization images.
		_, image_elements, _, _ = build_spectrometer_scene()
		focal_points_overlay: List[Tuple[float, float, float]] = []
		if PLOT_FOCAL_POINTS_ON_RAYTRACE:
			focal_points_overlay = estimate_focal_points_over_wavelength(
				RAYTRACE_SYNTHETIC_WL_MIN_NM,
				RAYTRACE_SYNTHETIC_WL_MAX_NM,
				FOCAL_POINT_OVERLAY_WL_STEP_NM,
				probe_offset_mm=WAVEFRONT_PROBE_OFFSET_MM,
			)
		raytrace_image_sources: List[RaySource] = [
			UniformSpectralSource(
				id="src-uniform-image",
				position=(X_S_MM, 0.0),
				rotation_deg=SOURCE_ROTATION_DEG,
				angular_width_deg=THETA_DIVERGENCE_DEG,
				ray_count=max(2, RAYTRACE_SYNTHETIC_WL_COUNT),
				angular_count=max(1, RAYTRACE_SYNTHETIC_ANGULAR_COUNT),
				min_wavelength_nm=RAYTRACE_SYNTHETIC_WL_MIN_NM,
				max_wavelength_nm=RAYTRACE_SYNTHETIC_WL_MAX_NM,
				power=SOURCE_POWER,
			)
		]
		image_rays = trace(sources=raytrace_image_sources, elements=image_elements, max_bounces=8, intensity_cutoff=1e-5)
		draw_scene_matplotlib(
			out_png,
			raytrace_image_sources,
			image_elements,
			image_rays,
			focal_points=focal_points_overlay,
			view_center=SCENE_VIEW_CENTER,
			view_size=SCENE_VIEW_SIZE,
			canvas_size=SCENE_CANVAS_SIZE,
			title="Ray Trace",
		)
		draw_scene_matplotlib(
			out_mono_png,
			raytrace_image_sources,
			image_elements,
			image_rays,
			view_center=SCENE_VIEW_CENTER,
			view_size=SCENE_VIEW_SIZE,
			canvas_size=SCENE_CANVAS_SIZE,
			title="Monochrome Ray Trace",
			monochrome=True,
		)
	plot_configuration_diagram(
		config_png,
		sources,
		elements,
		layout,
		view_center=SCENE_VIEW_CENTER,
		view_size=SCENE_VIEW_SIZE,
		canvas_size=SCENE_CANVAS_SIZE,
	)
	wavelength_position_rows: List[Tuple[float, float, float]] = []
	sensitivity_rows: List[Dict[str, float]] = []
	wavefront_spot_rows: List[Dict[str, float]] = []
	if SPECTRAL_TEST_ENABLED:
		overlap_calibration_csv: Optional[str] = None
		if USE_PREVIOUS_SPECTRAL_TESTING:
			if Path(previous_spectral_calibration_csv).exists():
				overlap_calibration_csv = previous_spectral_calibration_csv
			else:
				print(
					f"Warning: spectral test calibration file not found at {previous_spectral_calibration_csv}; "
					"overlap correction disabled."
				)
		plot_source_spectrum(source_plot_png, active_source_csv)
		plot_detector_intensity_vs_position(detector_plot_png, detectors[0])
		plot_spectrum_overlap(
			overlap_plot_png,
			detectors[0],
			active_source_csv,
			calibration_csv=overlap_calibration_csv,
			title="Spectral Testing Overlap" if spectral_test_suffix else "Source vs Detector Spectrum Overlap",
		)
		if GENERATE_CALIBRATION:
			calibration_rows = build_detector_calibration_rows(detectors[0], active_source_csv)
			plot_detector_calibration(calibration_plot_png, calibration_rows, detectors[0])
			write_detector_calibration_csv(calibration_csv, calibration_rows)

	if CONFIGURATION_STATS_ENABLED:
		sensitivity_rows = run_uniform_broadband_scan(
			SENSITIVITY_WL_MIN_NM,
			SENSITIVITY_WL_MAX_NM,
			SENSITIVITY_WL_STEP_NM,
			include_wavefront=True,
			wavefront_probe_offset_mm=WAVEFRONT_PROBE_OFFSET_MM,
		)
		performance = summarize_configuration_stats(
			sensitivity_rows,
			spatial_resolution_mm=RESOLUTION_SPATIAL_MM,
		)
		print_spectrometer_performance_report(performance)
		plot_sensitivity(sensitivity_plot_png, sensitivity_rows, sigma_nm=0.0)
		plot_wavefront_geometry(wavefront_plot_png, sensitivity_rows)
		plot_wavefront_focal_spot_vs_wavelength(wavefront_focal_spot_plot_png, sensitivity_rows)
		plot_detector_output(detector_histogram_png, detectors[0], bin_width_um=DETECTOR_HIST_BIN_WIDTH_UM)
		wavefront_spot_rows = [
			{
				"wavelength_nm": r.get("wavelength_nm", float("nan")),
				"wavefront_focal_spot_diameter_mm": r.get("wavefront_focal_spot_diameter_mm", float("nan")),
				"wavefront_focal_spot_fwhm_mm": r.get("wavefront_focal_spot_fwhm_mm", float("nan")),
			}
			for r in sensitivity_rows
			if not (r.get("wavefront_focal_spot_diameter_mm", float("nan")) != r.get("wavefront_focal_spot_diameter_mm", float("nan")))
		]
	else:
		print("Configuration stats disabled: skipped sensitivity and resolving-power calculations.")

	if CONFIGURATION_STATS_ENABLED and sensitivity_rows:
		scan_position_rows = build_wavelength_position_rows_from_scan(sensitivity_rows)
		wavelength_position_rows = plot_wavelength_vs_position(
			wavelength_vs_position_png,
			detectors[0],
			rows_override=scan_position_rows,
			rows_are_side_zero=True,
		)
	elif SPECTRAL_TEST_ENABLED:
		wavelength_position_rows = plot_wavelength_vs_position(wavelength_vs_position_png, detectors[0])

	if wavelength_position_rows:
		positions = [p for _, p, _ in wavelength_position_rows]
		exposed_min_mm = min(positions)
		exposed_max_mm = max(positions)
		exposed_span_mm = exposed_max_mm - exposed_min_mm
		print(
			"Detector exposed span (from wavelength-position points, side-zero): "
			f"min={exposed_min_mm:.6f} mm, max={exposed_max_mm:.6f} mm, span={exposed_span_mm:.6f} mm"
		)

	if SPECTRAL_TEST_ENABLED or CONFIGURATION_STATS_ENABLED:
		write_results_report(
			results_report_txt,
			performance,
			wavelength_position_rows,
			sensitivity_rows,
			wavefront_spot_rows,
		)
	if GENERATE_RAYTRACE_IMAGES:
		print(f"Saved visualization to {out_png}")
		print(f"Saved monochrome ray trace to {out_mono_png}")
	print(f"Saved configuration diagram to {config_png}")
	if SPECTRAL_TEST_ENABLED:
		print(f"Saved source spectrum plot to {source_plot_png}")
		print(f"Saved detector plot to {detector_plot_png}")
	if SPECTRAL_TEST_ENABLED or CONFIGURATION_STATS_ENABLED:
		print(f"Saved wavelength-vs-position plot to {wavelength_vs_position_png}")
	if SPECTRAL_TEST_ENABLED:
		print(f"Saved spectrum overlap plot to {overlap_plot_png}")
		if GENERATE_CALIBRATION:
			print(f"Saved detector calibration plot to {calibration_plot_png}")
			print(f"Saved detector calibration CSV to {calibration_csv}")
	if CONFIGURATION_STATS_ENABLED:
		print(f"Saved sensitivity plot to {sensitivity_plot_png}")
		print(f"Saved wavefront geometry plot to {wavefront_plot_png}")
		print(f"Saved wavefront focal spot plot to {wavefront_focal_spot_plot_png}")
		print(f"Saved detector histogram plot to {detector_histogram_png}")
	if SPECTRAL_TEST_ENABLED and USE_PREVIOUS_SPECTRAL_TESTING:
		print(
			"Spectral testing mode: detector output is traced from current geometry; "
			"previous calibration is applied only as overlap correction."
		)
	if SPECTRAL_TEST_ENABLED or CONFIGURATION_STATS_ENABLED:
		print(f"Saved configuration stats report to {results_report_txt}")


if __name__ == "__main__":
	main()

