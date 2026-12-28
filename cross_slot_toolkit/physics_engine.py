"""
physics_engine.py  —  Cross-Slot Microfluidic Mechanical Biomarker Toolkit
===========================================================================
Clean, fast, importable physics.  All assumptions documented.

KEY DESIGN: Trajectory uses the ANALYTICAL solution x(t)=x0·exp(-Ω·t),
y(t)=y0·exp(+Ω·t), exactly as in the paper (Eq.3-4).  The inlet Poiseuille
section is prepended as a fixed time offset so the animation shows the full
path from inlet → stagnation → outlet.
"""

import numpy as np
from scipy.optimize import curve_fit
from dataclasses import dataclass, field
from typing import Tuple, Dict
import warnings; warnings.filterwarnings('ignore')


# ─────────────────────────────────────────
#  DATA CLASSES
# ─────────────────────────────────────────

@dataclass
class FluidParams:
    viscosity_mPas: float = 110.0      # Paper: 0.85% methylcellulose
    density_kgm3:   float = 1065.0
    name:           str   = "0.85% Methylcellulose"

    @property
    def mu(self): return self.viscosity_mPas * 1e-3
    @property
    def rho(self): return self.density_kgm3


@dataclass
class DeviceParams:
    channel_width_um:  float = 290.0   # Paper: 290 µm
    channel_depth_um:  float = 265.0
    ext_region_um:     float = 100.0   # Const-Ω radius (PIV-confirmed)
    ext_onset_um:      float = 250.0   # Where ext flow starts (empirical)
    flow_rate_mL_hr:   float = 6.5

    @property
    def W(self):         return self.channel_width_um * 1e-6
    @property
    def H(self):         return self.channel_depth_um * 1e-6
    @property
    def R_ext(self):     return self.ext_region_um  * 1e-6
    @property
    def ext_onset(self): return self.ext_onset_um   * 1e-6

    def extensional_strain_rate(self) -> float:
        """Linear PIV fit: Ω ≈ 36.1·Q − 0.66  [s⁻¹]  (Table S2, paper)."""
        return max(36.1 * self.flow_rate_mL_hr - 0.66, 1.0)

    def reynolds_number(self, fluid: 'FluidParams') -> float:
        Q = self.flow_rate_mL_hr / 3.6e9       # m³/s
        U = Q / (self.W * self.H)
        return fluid.rho * U * self.W / fluid.mu


@dataclass
class ParticleParams:
    name:         str
    diameter_um:  float
    color:        str
    marker:       str
    G0_Pa:        float = 1723.0
    tau_ms:       float = 6.7
    use_membrane: bool  = False        # True → SLS membrane model (RBC)
    G0_mem_uNm:   float = 2.5         # 2-D membrane shear modulus, elastic arm
    G1_mem_uNm:   float = 4.0         # relaxation arm
    tau_mem_ms:   float = 0.10
    description:  str   = ""
    category:     str   = "Agarose"

    @property
    def R(self):        return self.diameter_um * 0.5e-6
    @property
    def tau_s(self):    return self.tau_ms * 1e-3
    @property
    def G0_mem(self):   return self.G0_mem_uNm * 1e-6
    @property
    def G1_mem(self):   return self.G1_mem_uNm * 1e-6
    @property
    def tau_mem(self):  return self.tau_mem_ms * 1e-3


# ─────────────────────────────────────────
#  PARTICLE LIBRARY
# ─────────────────────────────────────────

def build_particle_library() -> Dict[str, ParticleParams]:
    return {
        "Agarose 0.5% (paper)": ParticleParams(
            name="Agarose 0.5% (paper)", diameter_um=40.6,
            color="#00E5FF", marker="o", G0_Pa=1723, tau_ms=6.7,
            description="Calibration particle — Mamaghani & Dahl (2024).\n"
                        "KV fit: G₀=1723 Pa, τ=6.7 ms, η=11.6 Pa·s.",
            category="Agarose"),
        "RBC — Healthy": ParticleParams(
            name="RBC — Healthy", diameter_um=8.0,
            color="#4CAF50", marker="o", use_membrane=True,
            G0_mem_uNm=2.5, G1_mem_uNm=4.0, tau_mem_ms=0.10,
            description="Normal biconcave RBC.\nGs≈2.5 µN/m  "
                        "[Suresh 2006; Hochmuth & Waugh 1987].",
            category="RBC"),
        "RBC — Malaria (Trophozoite)": ParticleParams(
            name="RBC — Malaria (Trophozoite)", diameter_um=8.0,
            color="#F44336", marker="s", use_membrane=True,
            G0_mem_uNm=16.0, G1_mem_uNm=20.0, tau_mem_ms=0.08,
            description="P. falciparum trophozoite.\nGs≈16 µN/m (~6× stiffer)  "
                        "[Mills et al. 2004; Suresh et al. 2005].",
            category="RBC"),
        "RBC — Malaria (Schizont)": ParticleParams(
            name="RBC — Malaria (Schizont)", diameter_um=8.0,
            color="#9C27B0", marker="D", use_membrane=True,
            G0_mem_uNm=55.0, G1_mem_uNm=60.0, tau_mem_ms=0.05,
            description="P. falciparum schizont.\nGs≈55 µN/m (~20× stiffer)  "
                        "[Diez-Silva et al. 2010].",
            category="RBC"),
        "RBC — Sickle (Deoxy)": ParticleParams(
            name="RBC — Sickle (Deoxy)", diameter_um=7.0,
            color="#FF9800", marker="^", use_membrane=True,
            G0_mem_uNm=8.0, G1_mem_uNm=10.0, tau_mem_ms=0.15,
            description="Deoxygenated sickle-cell RBC.\nGs≈8 µN/m (~3× stiffer)  "
                        "[Brandão et al. 2003; Diez-Silva et al. 2010].",
            category="RBC"),
        "RBC — Sickle (Oxy)": ParticleParams(
            name="RBC — Sickle (Oxy)", diameter_um=7.5,
            color="#FFB74D", marker="v", use_membrane=True,
            G0_mem_uNm=4.0, G1_mem_uNm=5.0, tau_mem_ms=0.12,
            description="Oxygenated sickle-cell RBC.\nGs≈4 µN/m (~1.5× stiffer)  "
                        "[Brandão et al. 2003].",
            category="RBC"),
        "Leukocyte — Healthy Neutrophil": ParticleParams(
            name="Leukocyte — Healthy Neutrophil", diameter_um=12.0,
            color="#8BC34A", marker="o", G0_Pa=200, tau_ms=30,
            description="Healthy neutrophil.\nG₀≈200 Pa  [Lim et al. 2006].",
            category="Leukocyte"),
        "Leukocyte — Sepsis Activated": ParticleParams(
            name="Leukocyte — Sepsis Activated", diameter_um=14.0,
            color="#FF5722", marker="s", G0_Pa=450, tau_ms=20,
            description="Sepsis-activated leukocyte.\nG₀≈450 Pa (~2× stiffer)  "
                        "[Sorrells et al. 2023; Cytovale FDA device].",
            category="Leukocyte"),
        "Leukocyte — Cancer Cell (CTC)": ParticleParams(
            name="Leukocyte — Cancer Cell (CTC)", diameter_um=18.0,
            color="#E91E63", marker="D", G0_Pa=100, tau_ms=50,
            description="Circulating tumour cell.\nG₀≈100 Pa (softer than WBC)  "
                        "[Cross et al. 2007; Gossett et al. 2012].",
            category="Leukocyte"),
        "Custom Particle": ParticleParams(
            name="Custom Particle", diameter_um=25.0,
            color="#78909C", marker="o", G0_Pa=500, tau_ms=10,
            description="User-defined.  Edit all parameters freely.",
            category="Custom"),
    }


# ─────────────────────────────────────────
#  FLOW FIELD  (grid only — for plotting)
# ─────────────────────────────────────────

class FlowField:
    """
    Planar extensional flow: v = Ω(−x î + y ĵ).
    Used for vector-field visualisation only.
    Trajectories are computed analytically below.
    """
    def __init__(self, device: DeviceParams, fluid: FluidParams):
        self.device = device
        self.fluid  = fluid
        self.Omega  = device.extensional_strain_rate()

    def reynolds_number(self) -> float:
        return self.device.reynolds_number(self.fluid)

    def velocity_grid(self, L_um: float = 600, n: int = 55):
        L  = L_um * 1e-6; W = self.device.W
        xs = np.linspace(-L, L, n); ys = np.linspace(-L, L, n)
        X, Y = np.meshgrid(xs, ys)
        mask = (np.abs(X) <= W/2) | (np.abs(Y) <= W/2)
        U = np.where(mask, -self.Omega * X, np.nan)
        V = np.where(mask,  self.Omega * Y, np.nan)
        return X, Y, U, V


# ─────────────────────────────────────────
#  TRAJECTORY  (analytical)
# ─────────────────────────────────────────

def compute_trajectory(x0_um: float, y0_um: float,
                        Omega: float, device: DeviceParams,
                        n_pts: int = 1200) -> dict:
    """
    Analytical cross-slot trajectory.

    PHYSICS (uniform extensional flow, Eq.3 in paper):
        x(t) = x0 · exp(−Ω · t)
        y(t) = y0 · exp(+Ω · t)
    Combined: x·y = x0·y0 = const  → right hyperbola  (Eq.4)

    We prepend a straight-line Poiseuille inlet section
    so the animation shows the particle travelling from
    the inlet channel to the cross-slot.
    """
    x0 = x0_um * 1e-6
    y0 = max(abs(y0_um), 0.5) * 1e-6   # small y-offset required

    # Time until y reaches exit boundary (3×ext_onset as field-of-view edge)
    y_exit = device.ext_onset * 3.0
    if Omega > 0 and y0 > 0:
        t_exit = np.log(y_exit / y0) / Omega
    else:
        t_exit = 0.05

    t_exit = max(min(t_exit, 0.12), 0.005)
    t_ext  = np.linspace(0.0, t_exit, n_pts)

    x_ext = x0 * np.exp(-Omega * t_ext)
    y_ext = y0 * np.exp( Omega * t_ext)

    # ── Prepend inlet section ──
    # Particle travels from x_inlet → x0 in straight line at constant speed
    x_inlet_start = min(x0_um * 1.8, -device.ext_onset_um * 2) * 1e-6
    U_inlet = Omega * device.ext_onset   # characteristic inlet speed
    t_inlet = abs(x0 - x_inlet_start) / max(U_inlet, 1e-6)
    n_inlet = max(int(n_pts * 0.3), 50)
    t_in    = np.linspace(-t_inlet, 0.0, n_inlet)
    x_in    = np.linspace(x_inlet_start, x0, n_inlet)
    y_in    = np.full(n_inlet, y0)

    # Concatenate
    t_all = np.concatenate([t_in, t_ext])
    x_all = np.concatenate([x_in, x_ext])
    y_all = np.concatenate([y_in, y_ext])
    r_all = np.sqrt(x_all**2 + y_all**2)

    # ext_onset index: first point where r ≤ ext_onset
    ext_mask = r_all <= device.ext_onset
    t_ext_start = t_all[ext_mask][0] if np.any(ext_mask) else 0.0

    return {
        't': t_all, 'x': x_all, 'y': y_all, 'r': r_all,
        't_ext_start': t_ext_start,
        'n_inlet': n_inlet,
    }


# ─────────────────────────────────────────
#  MECHANICS ENGINE
# ─────────────────────────────────────────

class MechanicsEngine:
    """
    ── KELVIN-VOIGT (agarose, leukocytes) ──
    σ₀ = (5/2)·µ·Ω       [Murata 1981 — stress on elastic sphere at stagnation]
    ε(t) = (σ₀/G₀)(1 − exp(−t/τ))            [Eq. 6, paper]

    ── SLS MEMBRANE (RBC) ──
    G_eff = (G₀_mem + G₁_mem) / R    [effective 3-D modulus from 2-D membrane]
    ε(t) = (σ₀/G_eff)(1 − α·exp(−t/τ_SLS)),  α = G₁/(G₀+G₁)
    """

    def __init__(self, fluid: FluidParams, Omega: float):
        self.fluid = fluid
        self.Omega = Omega

    @property
    def sigma0(self) -> float:
        return (5.0/2.0) * self.fluid.mu * self.Omega

    def kv_strain(self, t: np.ndarray, G0: float, tau: float) -> np.ndarray:
        return (self.sigma0 / G0) * (1.0 - np.exp(-t / max(tau, 1e-9)))

    def sls_strain(self, t: np.ndarray, G0m: float, G1m: float,
                   tau_m: float, R: float) -> np.ndarray:
        G_tot = (G0m + G1m) / R
        alpha = G1m / (G0m + G1m)
        return (self.sigma0 / G_tot) * (1.0 - alpha * np.exp(-t / max(tau_m, 1e-9)))

    def equilibrium_strain(self, p: ParticleParams) -> float:
        G = (p.G0_mem + p.G1_mem) / p.R if p.use_membrane else p.G0_Pa
        return self.sigma0 / G

    def compute_history(self, traj: dict, p: ParticleParams) -> np.ndarray:
        t   = traj['t']
        dt  = np.maximum(t - traj['t_ext_start'], 0.0)
        eps = (self.sls_strain(dt, p.G0_mem, p.G1_mem, p.tau_mem, p.R)
               if p.use_membrane
               else self.kv_strain(dt, p.G0_Pa, p.tau_s))
        eps[t < traj['t_ext_start']] = 0.0
        return eps

    def time_to_pct(self, p: ParticleParams, pct: float = 0.9) -> float:
        if p.use_membrane:
            alpha = p.G1_mem / (p.G0_mem + p.G1_mem)
            arg   = (1.0 - pct) / max(alpha, 1e-9)
            return -p.tau_mem * np.log(max(arg, 1e-9))
        return -p.tau_s * np.log(max(1.0 - pct, 1e-9))

    def fit_kv(self, t_data: np.ndarray, eps_data: np.ndarray) -> Tuple:
        s0 = self.sigma0
        def model(t, G0, tau): return (s0/G0)*(1.0-np.exp(-t/tau))
        try:
            po, _ = curve_fit(model, t_data, eps_data,
                              p0=[1000.0, 0.01], bounds=([1.0, 1e-5], [1e7, 1.0]))
            return float(po[0]), float(po[1]), float(po[0]*po[1])
        except Exception:
            return float('nan'), float('nan'), float('nan')


# ─────────────────────────────────────────
#  SHAPE ENGINE
# ─────────────────────────────────────────

class ShapeEngine:
    """Taylor strain ε = (b−a)/(b+a) → ellipse semi-axes."""

    @staticmethod
    def axes_um(strain: float, R_um: float) -> Tuple[float, float]:
        a = max(R_um * (1.0 - strain), 0.5)
        b = max(R_um * (1.0 + strain), 0.5)
        return a, b   # (x semi-axis, y semi-axis)


# ─────────────────────────────────────────
#  EXISTING METHODS DATABASE
# ─────────────────────────────────────────

EXISTING_METHODS = {
    "AFM": {
        "full_name": "Atomic Force Microscopy",
        "throughput": 1/60, "accuracy": 95, "contact": True,
        "cost_usd": 150000, "sample_uL": 1000, "detect_fold": 1.2,
        "color": "#607D8B",
        "notes": "Gold standard; ~1 cell/min; contact-based; $150k."
    },
    "Micropipette": {
        "full_name": "Micropipette Aspiration",
        "throughput": 1/60, "accuracy": 90, "contact": True,
        "cost_usd": 50000, "sample_uL": 500, "detect_fold": 1.3,
        "color": "#795548",
        "notes": "Classic. Skilled operator. Invasive. Low throughput."
    },
    "Optical Tweezers": {
        "full_name": "Optical Tweezers",
        "throughput": 1/30, "accuracy": 92, "contact": False,
        "cost_usd": 200000, "sample_uL": 10, "detect_fold": 1.15,
        "color": "#9E9E9E",
        "notes": "High accuracy. $200k. 2 cells/min."
    },
    "RT-DC": {
        "full_name": "Real-Time Deformability Cytometry",
        "throughput": 100, "accuracy": 75, "contact": False,
        "cost_usd": 80000, "sample_uL": 200, "detect_fold": 1.5,
        "color": "#03A9F4",
        "notes": "High throughput. Empirical calibration needed. $80k."
    },
    "Inertial uF": {
        "full_name": "Inertial Microfluidics (Gossett)",
        "throughput": 2000, "accuracy": 65, "contact": False,
        "cost_usd": 20000, "sample_uL": 1000, "detect_fold": 2.0,
        "color": "#FF9800",
        "notes": "Highest throughput. Relative deformability only. No true G₀."
    },
    "Cross-Slot Creep": {
        "full_name": "Cross-Slot Creep (This Toolkit)",
        "throughput": 1.5, "accuracy": 88, "contact": False,
        "cost_usd": 5000, "sample_uL": 5, "detect_fold": 1.2,
        "color": "#00E5FF",
        "notes": "Analytical G₀, τ, η — no calibration. Low Re, label-free, 5 µL sample."
    },
}
