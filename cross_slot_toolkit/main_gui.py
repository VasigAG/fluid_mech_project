"""
main_gui.py  —  Cross-Slot Microfluidic Mechanical Biomarker Research Toolkit
==============================================================================
macOS / Windows / Linux compatible.

Run:
    python main_gui.py

Requirements (install ONE of these sets):
    pip install PyQt5 matplotlib scipy numpy       (Linux/Windows)
    pip install PySide6 matplotlib scipy numpy     (macOS recommended)
    pip install PyQt5 matplotlib scipy numpy       (macOS also works)

macOS note: if nothing opens, run:
    pip install PySide6 matplotlib scipy numpy
then retry.
"""

# ── 1. Fix matplotlib backend BEFORE any other import ──────────────
import os, sys

# Suppress macOS warnings
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

import matplotlib
matplotlib.use("Agg")           # safe headless default; swapped to Qt below
import matplotlib.pyplot as _plt_unused  # force init now, before Qt loads

# ── Version compatibility shim ─────────────────────────────────────
import matplotlib as _mpl
_MPL_VERSION = tuple(int(x) for x in _mpl.__version__.split(".")[:2])

def _streamplot(ax, x, y, u, v, alpha=0.65, **kw):
    """Wrapper: alpha kwarg only in mpl >= 3.8, use set_alpha otherwise."""
    sp = ax.streamplot(x, y, u, v, **kw)
    if _MPL_VERSION < (3, 8):
        try:
            sp.lines.set_alpha(alpha)
            sp.arrows.set_alpha(alpha)
        except Exception:
            pass
    return sp

# ── 2. Qt auto-detection ────────────────────────────────────────────
_QT = None
for _candidate in ("PyQt5", "PySide6"):
    try:
        if _candidate == "PyQt5":
            from PyQt5.QtWidgets import QApplication as _QApp
            _QT = "PyQt5"
        else:
            from PySide6.QtWidgets import QApplication as _QApp
            _QT = "PySide6"
        break
    except ImportError:
        continue

if _QT is None:
    print("ERROR: No Qt binding found.")
    print("Install one of:")
    print("  pip install PySide6 matplotlib scipy numpy   (recommended on macOS)")
    print("  pip install PyQt5  matplotlib scipy numpy")
    sys.exit(1)

# ── 3. Switch matplotlib to the detected Qt backend ─────────────────
matplotlib.use(f"Qt5Agg" if _QT == "PyQt5" else "QtAgg")

# ── 4. Now import everything ────────────────────────────────────────
import numpy as np
import warnings; warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import physics_engine as pe

if _QT == "PyQt5":
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QTabWidget, QWidget,
        QVBoxLayout, QHBoxLayout, QGridLayout,
        QLabel, QSlider, QDoubleSpinBox,
        QComboBox, QPushButton, QGroupBox, QTextEdit,
        QScrollArea, QCheckBox, QRadioButton, QSizePolicy,
        QProgressBar,
    )
    from PyQt5.QtCore  import Qt, QTimer, pyqtSignal as Signal
    from PyQt5.QtGui   import QFont, QColor, QPalette
else:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QTabWidget, QWidget,
        QVBoxLayout, QHBoxLayout, QGridLayout,
        QLabel, QSlider, QDoubleSpinBox,
        QComboBox, QPushButton, QGroupBox, QTextEdit,
        QScrollArea, QCheckBox, QRadioButton, QSizePolicy,
        QProgressBar,
    )
    from PySide6.QtCore  import Qt, QTimer, Signal
    from PySide6.QtGui   import QFont, QColor, QPalette

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure  import Figure
from matplotlib.patches import Ellipse, Circle
from matplotlib.gridspec import GridSpec
import matplotlib.cm   as cm

# ═══════════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ═══════════════════════════════════════════════════════════════════
BG      = "#0f1117"
BG2     = "#1a1a2e"
ACCENT  = "#00E5FF"
ACC2    = "#FF9800"
TEXT    = "#E0E0E0"
DIM     = "#888888"
GREEN   = "#4CAF50"
RED     = "#F44336"
YELLOW  = "#FFD600"
BORDER  = "#2a2a3e"

STYLE = f"""
QMainWindow,QWidget{{background:{BG};color:{TEXT};font-family:'Segoe UI',Arial,sans-serif;font-size:13px;}}
QTabWidget::pane{{border:1px solid {BORDER};background:{BG};}}
QTabBar::tab{{background:{BG2};color:{DIM};padding:10px 18px;border-radius:4px 4px 0 0;margin-right:2px;}}
QTabBar::tab:selected{{background:{ACCENT};color:#000;font-weight:bold;}}
QTabBar::tab:hover{{background:#263238;color:{TEXT};}}
QGroupBox{{border:1px solid {BORDER};border-radius:6px;margin-top:12px;padding:10px;
           font-weight:bold;color:{ACCENT};font-size:12px;}}
QGroupBox::title{{subcontrol-origin:margin;left:12px;padding:0 4px;}}
QPushButton{{background:{ACCENT};color:#000;border-radius:5px;padding:8px 16px;font-weight:bold;}}
QPushButton:hover{{background:#26C6DA;}} QPushButton:pressed{{background:#00ACC1;}}
QPushButton#sec{{background:{BG2};color:{TEXT};border:1px solid {BORDER};}}
QPushButton#sec:hover{{background:#263238;}}
QSlider::groove:horizontal{{height:6px;background:{BORDER};border-radius:3px;}}
QSlider::handle:horizontal{{background:{ACCENT};width:16px;height:16px;margin:-5px 0;border-radius:8px;}}
QSlider::sub-page:horizontal{{background:{ACCENT};border-radius:3px;}}
QDoubleSpinBox,QSpinBox,QComboBox{{background:{BG2};color:{TEXT};border:1px solid {BORDER};
  border-radius:4px;padding:4px 8px;font-size:12px;min-height:24px;}}
QComboBox::drop-down{{border:none;width:20px;}}
QComboBox QAbstractItemView{{background:{BG2};color:{TEXT};selection-background-color:{ACCENT};}}
QLabel{{color:{TEXT};}}
QLabel#title{{color:{ACCENT};font-size:15px;font-weight:bold;}}
QLabel#sub{{color:{DIM};font-size:11px;}}
QLabel#val{{color:{ACC2};font-weight:bold;font-size:13px;}}
QLabel#good{{color:{GREEN};font-weight:bold;}}
QLabel#warn{{color:{YELLOW};font-weight:bold;}}
QLabel#bad{{color:{RED};font-weight:bold;}}
QTextEdit{{background:{BG2};color:{TEXT};border:1px solid {BORDER};border-radius:4px;
           font-family:'Menlo','Consolas','Courier New',monospace;font-size:12px;}}
QScrollBar:vertical{{background:{BG2};width:8px;border-radius:4px;}}
QScrollBar::handle:vertical{{background:{BORDER};border-radius:4px;min-height:20px;}}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{{height:0px;}}
QCheckBox{{color:{TEXT};spacing:6px;}}
QCheckBox::indicator{{width:16px;height:16px;border:1px solid {BORDER};
  border-radius:3px;background:{BG2};}}
QCheckBox::indicator:checked{{background:{ACCENT};border-color:{ACCENT};}}
QRadioButton{{color:{TEXT};spacing:6px;}}
QRadioButton::indicator{{width:14px;height:14px;border-radius:7px;border:1px solid {BORDER};background:{BG2};}}
QRadioButton::indicator:checked{{background:{ACCENT};border-color:{ACCENT};}}
QProgressBar{{background:{BG2};border:1px solid {BORDER};border-radius:4px;height:8px;text-align:center;}}
QProgressBar::chunk{{background:{ACCENT};border-radius:4px;}}
"""

# ═══════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════

def sa(ax, title="", xl="", yl=""):
    """Style a matplotlib axes."""
    ax.set_facecolor(BG2)
    ax.tick_params(colors=TEXT, labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
    if title: ax.set_title(title, color=ACCENT, fontsize=11, pad=8)
    if xl:    ax.set_xlabel(xl,    color=DIM,    fontsize=9)
    if yl:    ax.set_ylabel(yl,    color=DIM,    fontsize=9)
    return ax


class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, w=9, h=6):
        self.fig = Figure(figsize=(w, h), facecolor=BG, tight_layout=True)
        super().__init__(self.fig)
        if parent:
            self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.updateGeometry()

    def redraw(self):
        try:
            self.fig.tight_layout(pad=1.5)
        except Exception:
            pass
        self.draw()


class ParamRow(QWidget):
    """A labelled slider + spinbox row with two-way sync."""

    if _QT == "PyQt5":
        from PyQt5.QtCore import pyqtSignal
        changed = pyqtSignal(float)
    else:
        changed = Signal(float)

    def __init__(self, label, unit, lo, hi, val, dec=1, tip=""):
        super().__init__()
        self._upd = False
        self.lo, self.hi, self.dec = lo, hi, dec
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(4)

        lbl = QLabel(f"{label}:")
        lbl.setFixedWidth(185)
        lbl.setToolTip(tip)

        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(dec)
        self.spin.setValue(val)
        self.spin.setSuffix(f"  {unit}")
        self.spin.setFixedWidth(120)
        self.spin.setToolTip(tip)

        self.sld = QSlider(Qt.Horizontal)
        self.sld.setRange(0, 1000)
        self.sld.setValue(self._v2s(val))
        self.sld.setToolTip(tip)

        lay.addWidget(lbl,      0, 0)
        lay.addWidget(self.sld, 0, 1)
        lay.addWidget(self.spin,0, 2)

        self.sld.valueChanged.connect(self._sld_ch)
        self.spin.valueChanged.connect(self._spn_ch)

    def _v2s(self, v):
        return int(1000 * (v - self.lo) / max(self.hi - self.lo, 1e-12))

    def _s2v(self, s):
        return self.lo + s / 1000.0 * (self.hi - self.lo)

    def _sld_ch(self, s):
        if self._upd: return
        self._upd = True
        v = round(self._s2v(s), self.dec)
        self.spin.setValue(v)
        self._upd = False
        self.changed.emit(v)

    def _spn_ch(self, v):
        if self._upd: return
        self._upd = True
        self.sld.setValue(self._v2s(v))
        self._upd = False
        self.changed.emit(v)

    def value(self):
        return self.spin.value()

    def set_value(self, v):
        self._upd = True
        self.spin.setValue(v)
        self.sld.setValue(self._v2s(v))
        self._upd = False


def sep():
    """Horizontal separator line."""
    f = QWidget(); f.setFixedHeight(1)
    f.setStyleSheet(f"background:{BORDER};")
    return f


# ═══════════════════════════════════════════════════════════════════
#  TAB 1 — FLOW FIELD
# ═══════════════════════════════════════════════════════════════════

class FlowFieldTab(QWidget):
    def __init__(self):
        super().__init__()
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        # ── left panel ──────────────────────────────────────────
        ctrl = QWidget(); ctrl.setFixedWidth(305)
        cl   = QVBoxLayout(ctrl); cl.setAlignment(Qt.AlignTop); cl.setSpacing(6)

        t = QLabel("Flow Field Simulator"); t.setObjectName("title"); cl.addWidget(t)
        s = QLabel("Visualise the planar extensional flow field.\n"
                   "All sliders update the plot instantly.")
        s.setObjectName("sub"); s.setWordWrap(True); cl.addWidget(s)
        cl.addWidget(sep())

        gb1 = QGroupBox("Device & Flow Conditions")
        g1  = QVBoxLayout(gb1)
        self.w_W  = ParamRow("Channel width",   "µm",     50, 800, 290, 0,
            "Cross-slot channel width W.  Paper: 290 µm.")
        self.w_Q  = ParamRow("Flow rate",        "mL/hr",   1,  50, 6.5, 1,
            "Inlet flow rate Q.  Paper: 6.5–9.5 mL/hr.")
        self.w_mu = ParamRow("Fluid viscosity",  "mPa·s",   1, 500, 110, 1,
            "Dynamic viscosity µ.  Paper: 110 mPa·s (0.85% methylcellulose).\n"
            "For RBC experiments use µ ≈ 1.2 mPa·s (plasma).")
        for w in [self.w_W, self.w_Q, self.w_mu]:
            g1.addWidget(w); w.changed.connect(self.replot)
        cl.addWidget(gb1)

        gb2 = QGroupBox("Display Options")
        g2  = QVBoxLayout(gb2)
        self.cb_sl  = QCheckBox("Streamlines");      self.cb_sl.setChecked(True)
        self.cb_reg = QCheckBox("Region markers");   self.cb_reg.setChecked(True)
        self.cb_grd = QCheckBox("Show gradient map (∂u/∂x)"); self.cb_grd.setChecked(False)
        for c in [self.cb_sl, self.cb_reg, self.cb_grd]:
            g2.addWidget(c); c.stateChanged.connect(self.replot)
        cl.addWidget(gb2)

        gb3 = QGroupBox("Live Values")
        g3  = QGridLayout(gb3)
        self.lRe   = QLabel("Re = –");  self.lRe.setObjectName("val")
        self.lOm   = QLabel("Ω = –");   self.lOm.setObjectName("val")
        self.lNote = QLabel("")
        self.lNote.setWordWrap(True)
        g3.addWidget(QLabel("Reynolds number:"),  0, 0); g3.addWidget(self.lRe,   0, 1)
        g3.addWidget(QLabel("Strain rate Ω:"),    1, 0); g3.addWidget(self.lOm,   1, 1)
        g3.addWidget(self.lNote,                  2, 0, 1, 2)
        cl.addWidget(gb3)

        cl.addWidget(QPushButton("Refresh", clicked=self.replot))
        cl.addStretch()
        root.addWidget(ctrl)

        # ── right canvas ─────────────────────────────────────────
        self.cv = MplCanvas(w=12, h=8)
        root.addWidget(self.cv)
        self.replot()

    def _physics(self):
        dev = pe.DeviceParams(channel_width_um=self.w_W.value(),
                              flow_rate_mL_hr=self.w_Q.value())
        fl  = pe.FluidParams(viscosity_mPas=self.w_mu.value())
        return dev, fl, pe.FlowField(dev, fl)

    def replot(self):
        if not hasattr(self, 'cv'): return
        dev, fl, flow = self._physics()
        Re = flow.reynolds_number()
        Om = flow.Omega
        self.lRe.setText(f"Re = {Re:.4f}")
        self.lOm.setText(f"Ω = {Om:.1f} s⁻¹")
        if Re < 0.1:
            col, note = GREEN, "✓ Stokes regime — model valid"
        elif Re < 1:
            col, note = YELLOW, "⚠ Re approaching 1 — inertia growing"
        else:
            col, note = RED, "✗ Inertia significant — model invalid"
        self.lRe.setStyleSheet(f"color:{col};font-weight:bold;")
        self.lNote.setText(note)
        self.lNote.setStyleSheet(f"color:{col};")

        fig = self.cv.fig; fig.clear()
        gs  = GridSpec(2, 3, figure=fig, hspace=0.48, wspace=0.38,
                       left=0.06, right=0.97, top=0.92, bottom=0.07)
        ax1 = fig.add_subplot(gs[:, :2])
        ax2 = fig.add_subplot(gs[0,  2])
        ax3 = fig.add_subplot(gs[1,  2])

        L = max(dev.channel_width_um * 2.2, 550) * 1e-6
        X, Y, U, V = flow.velocity_grid(L_um=L * 1e6, n=55)
        spd = np.sqrt(np.nan_to_num(U)**2 + np.nan_to_num(V)**2)

        cf = ax1.contourf(X*1e6, Y*1e6, spd*1e3, levels=40,
                           cmap="plasma", alpha=0.82)
        cb = fig.colorbar(cf, ax=ax1, fraction=0.03, pad=0.02)
        cb.set_label("|v| [mm/s]", color=DIM, fontsize=8)
        for tl in cb.ax.yaxis.get_ticklabels():
            tl.set_color(TEXT)

        if self.cb_sl.isChecked():
            _streamplot(ax1, X[0]*1e6, Y[:, 0]*1e6,
                         np.nan_to_num(U), np.nan_to_num(V),
                         alpha=0.65, color="white", linewidth=0.7,
                         density=1.3, arrowsize=0.9)

        ax1.plot(0, 0, "*", color=YELLOW, ms=18, zorder=10,
                  label="Stagnation point")

        if self.cb_reg.isChecked():
            th = np.linspace(0, 2*np.pi, 300)
            ax1.plot(dev.R_ext*1e6*np.cos(th), dev.R_ext*1e6*np.sin(th),
                      "--", color=ACCENT, lw=2,
                      label=f"Const. Ω (r ≤ {dev.ext_region_um:.0f} µm)")
            ax1.plot(dev.ext_onset*1e6*np.cos(th), dev.ext_onset*1e6*np.sin(th),
                      ":", color=ACC2, lw=1.5,
                      label=f"Ext. onset (r ≤ {dev.ext_onset_um:.0f} µm)")
            for sg in [-1, 1]:
                ax1.axhline(sg*dev.W/2*1e6, color="#555", lw=1.5)
                ax1.axvline(sg*dev.W/2*1e6, color="#555", lw=1.5)

        sa(ax1, "Cross-Slot Velocity Field", "x [µm]", "y [µm]")
        ax1.legend(fontsize=8, facecolor=BG2, labelcolor=TEXT, loc="upper right")
        ax1.set_xlim(-L*1e6, L*1e6); ax1.set_ylim(-L*1e6, L*1e6)

        # gradient strip
        xl = np.linspace(-L, L, 400)
        if self.cb_grd.isChecked():
            Ug = np.where(np.abs(xl) < dev.W/2, -1.0, 0.0)
            Vg = np.where(np.abs(xl) < dev.W/2,  1.0, 0.0)
            ax2.fill_between(xl*1e6, Ug, alpha=0.35, color="#2196F3")
            ax2.fill_between(xl*1e6, Vg, alpha=0.35, color=RED)
        ax2.plot(xl*1e6, np.where(np.abs(xl)<dev.W/2,-1.0,0.0),
                  color="#2196F3", lw=2, label="∂u/∂x / Ω")
        ax2.plot(xl*1e6, np.where(np.abs(xl)<dev.W/2, 1.0,0.0),
                  color=RED, lw=2, ls="--", label="∂v/∂y / Ω")
        ax2.axhline(0, color=DIM, lw=0.8)
        ax2.axvline(-dev.R_ext*1e6, color=ACCENT, lw=1, ls=":", alpha=0.6)
        ax2.axvline( dev.R_ext*1e6, color=ACCENT, lw=1, ls=":", alpha=0.6)
        sa(ax2, "Velocity Gradient (normalised)", "x [µm]", "∂ / Ω")
        ax2.legend(fontsize=7, facecolor=BG2, labelcolor=TEXT)
        ax2.set_xlim(-L*1e6, L*1e6)

        rv = np.linspace(0, dev.R_ext * 1.5, 200)
        vt = Om * rv * 1e3
        np.random.seed(42)
        noise = np.random.normal(0, Om * 1.5e-6 * 1e3, len(rv))
        ax3.scatter(rv*1e6, vt + noise, c=DIM, s=8, alpha=0.35,
                     label="Simulated PIV data")
        ax3.plot(rv*1e6, vt, color=ACCENT, lw=2.5,
                  label=f"|v| = Ω·r   (Ω = {Om:.0f} s⁻¹)")
        ax3.axvline(dev.R_ext*1e6, color=ACCENT, lw=1.5, ls="--", alpha=0.7)
        sa(ax3, "|v| vs r  — confirms Eq. 2", "r [µm]", "|v| [mm/s]")
        ax3.legend(fontsize=7, facecolor=BG2, labelcolor=TEXT)

        fig.patch.set_facecolor(BG)
        self.cv.redraw()


# ═══════════════════════════════════════════════════════════════════
#  TAB 2 — ANIMATED CREEP EXPERIMENT
# ═══════════════════════════════════════════════════════════════════

class CreepTab(QWidget):
    def __init__(self):
        super().__init__()
        self.lib   = pe.build_particle_library()
        self._fi   = 0
        self._data = None   # precomputed dict

        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        ctrl = QWidget(); ctrl.setFixedWidth(315)
        cl   = QVBoxLayout(ctrl); cl.setAlignment(Qt.AlignTop); cl.setSpacing(6)

        t = QLabel("Real-Time Creep Simulator"); t.setObjectName("title"); cl.addWidget(t)
        s = QLabel("Press ▶ Run.  The particle deforms live as it flows\n"
                   "through the extensional flow region.")
        s.setObjectName("sub"); s.setWordWrap(True); cl.addWidget(s)
        cl.addWidget(sep())

        # particle selector
        gb_p = QGroupBox("Particle / Cell Type")
        gp   = QVBoxLayout(gb_p)
        self.combo = QComboBox()
        for n in self.lib:
            self.combo.addItem(n)
        gp.addWidget(self.combo)
        self.ldesc = QLabel("")
        self.ldesc.setObjectName("sub")
        self.ldesc.setWordWrap(True)
        self.ldesc.setMaximumWidth(290)
        gp.addWidget(self.ldesc)
        cl.addWidget(gb_p)
        self.combo.currentTextChanged.connect(self._on_particle)

        # mechanical params
        gb_m = QGroupBox("Mechanical Parameters")
        gm   = QVBoxLayout(gb_m)
        self.w_G0  = ParamRow("Elastic modulus G₀", "Pa",     10, 50000, 1723, 0,
            "Spring stiffness G₀.  Stiffer = less deformation.")
        self.w_tau = ParamRow("Retardation time τ",  "ms",    0.1,  200,   6.7, 1,
            "KV retardation time τ = η/G₀.  Larger = slower response.")
        self.w_d   = ParamRow("Particle diameter",   "µm",      1,  100,  40.6, 1,
            "Visual size only (not used in strain formula).")
        for w in [self.w_G0, self.w_tau, self.w_d]:
            gm.addWidget(w)
        cl.addWidget(gb_m)

        # flow params
        gb_f = QGroupBox("Flow Conditions")
        gf   = QVBoxLayout(gb_f)
        self.w_om = ParamRow("Strain rate Ω",  "s⁻¹",    10, 800, 234, 1,
            "Extensional strain rate Ω.  Higher → faster deformation.\n"
            "Paper (agarose): 234–343 s⁻¹.\n"
            "RBC experiments: use 10–50 s⁻¹ with µ ≈ 1.2 mPa·s.")
        self.w_mu = ParamRow("Fluid viscosity µ", "mPa·s",  1, 500, 110, 1,
            "Carrier fluid viscosity.\n"
            "Paper: 110 mPa·s (methylcellulose).\n"
            "For RBC studies use 1.2 mPa·s (plasma).")
        self.w_y0 = ParamRow("Lateral offset y₀", "µm",   0.1,  30,   2, 1,
            "y-offset from centreline.  < 5 µm = well-centred.")
        for w in [self.w_om, self.w_mu, self.w_y0]:
            gf.addWidget(w)
        cl.addWidget(gb_f)

        # animation controls
        gb_a = QGroupBox("Animation Controls")
        ga   = QVBoxLayout(gb_a)
        row  = QHBoxLayout()
        self.btn_run   = QPushButton("▶  Run")
        self.btn_pause = QPushButton("⏸  Pause"); self.btn_pause.setObjectName("sec")
        self.btn_rst   = QPushButton("⏮  Reset"); self.btn_rst.setObjectName("sec")
        self.btn_run.clicked.connect(self._run)
        self.btn_pause.clicked.connect(self._pause)
        self.btn_rst.clicked.connect(self._reset)
        for b in [self.btn_run, self.btn_pause, self.btn_rst]:
            row.addWidget(b)
        ga.addLayout(row)
        self.w_spd = ParamRow("Speed multiplier", "×", 0.2, 20, 1.0, 1,
            "Animation playback speed.")
        ga.addWidget(self.w_spd)
        self.prog = QProgressBar(); self.prog.setValue(0)
        ga.addWidget(self.prog)
        cl.addWidget(gb_a)

        # live readout
        gb_r = QGroupBox("Live Readout")
        gr   = QGridLayout(gb_r)
        self.l_eps  = QLabel("ε = —");      self.l_eps.setObjectName("val")
        self.l_t    = QLabel("t = —");      self.l_t.setObjectName("val")
        self.l_eeq  = QLabel("ε_eq = —");   self.l_eeq.setObjectName("val")
        self.l_pct  = QLabel("0% of ε_eq"); self.l_pct.setObjectName("sub")
        gr.addWidget(QLabel("Strain ε:"),   0, 0); gr.addWidget(self.l_eps,  0, 1)
        gr.addWidget(QLabel("Time:"),       1, 0); gr.addWidget(self.l_t,    1, 1)
        gr.addWidget(QLabel("ε_eq (t→∞):"),2, 0); gr.addWidget(self.l_eeq,  2, 1)
        gr.addWidget(self.l_pct,            3, 1)
        cl.addWidget(gb_r)
        cl.addStretch()
        root.addWidget(ctrl)

        self.cv = MplCanvas(w=12, h=8)
        root.addWidget(self.cv)

        self.timer = QTimer()
        self.timer.timeout.connect(self._step)

        self._on_particle(self.combo.currentText())
        self._precompute()
        self._draw(0)

    def _on_particle(self, name):
        p = self.lib.get(name)
        if not p: return
        self.ldesc.setText(p.description)
        if not p.use_membrane:
            self.w_G0.set_value(p.G0_Pa)
            self.w_tau.set_value(p.tau_ms)
        else:
            G_eff = (p.G0_mem_uNm + p.G1_mem_uNm) * 1e-6 / p.R
            self.w_G0.set_value(min(max(round(G_eff), 10), 50000))
            self.w_tau.set_value(p.tau_mem_ms)
        self.w_d.set_value(p.diameter_um)

    def _precompute(self):
        Om  = self.w_om.value()
        fl  = pe.FluidParams(viscosity_mPas=self.w_mu.value())
        dev = pe.DeviceParams()

        traj = pe.compute_trajectory(-400, self.w_y0.value(), Om, dev, n_pts=1200)

        p_raw = self.lib.get(self.combo.currentText(), list(self.lib.values())[0])
        p = pe.ParticleParams(
            name=p_raw.name, diameter_um=self.w_d.value(),
            color=p_raw.color, marker=p_raw.marker,
            use_membrane=False,
            G0_Pa=self.w_G0.value(), tau_ms=self.w_tau.value()
        )
        mech = pe.MechanicsEngine(fl, Om)
        eps  = mech.compute_history(traj, p)
        eeq  = mech.equilibrium_strain(p)

        self._data  = dict(traj=traj, eps=eps, p=p,
                           eeq=eeq, Om=Om, dev=dev)
        self.l_eeq.setText(f"ε_eq = {eeq:.5f}")
        self._fi = 0
        self.prog.setValue(0)

    def _draw(self, fi):
        if not self._data: return
        d    = self._data
        traj = d["traj"]; eps_all = d["eps"]
        p    = d["p"];    dev = d["dev"]
        Om   = d["Om"]
        N    = len(traj["t"])
        fi   = min(fi, N - 1)

        x_all = traj["x"]; y_all = traj["y"]
        t_ext = traj["t_ext_start"]
        eps_now = eps_all[fi]
        t_now_ms = (traj["t"][fi] - t_ext) * 1e3

        fig = self.cv.fig; fig.clear()
        gs  = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35,
                       left=0.06, right=0.97, top=0.92, bottom=0.07)
        ax_flow  = fig.add_subplot(gs[:, 0])
        ax_eps   = fig.add_subplot(gs[0,  1])
        ax_shape = fig.add_subplot(gs[1,  1])

        # ── flow background ──
        L  = max(abs(x_all.min()), y_all.max(), dev.W * 3) * 1.05
        Ng = 38
        xg = np.linspace(-L, L, Ng); yg = np.linspace(-L, L, Ng)
        Xg, Yg = np.meshgrid(xg, yg)
        Wc  = dev.W
        mk  = (np.abs(Xg) <= Wc/2) | (np.abs(Yg) <= Wc/2)
        SPD = np.where(mk, Om * np.sqrt(Xg**2 + Yg**2) * 1e3, np.nan)
        ax_flow.contourf(Xg*1e6, Yg*1e6, np.nan_to_num(SPD),
                          levels=28, cmap="plasma", alpha=0.45)
        for sg in [-1, 1]:
            ax_flow.axhline(sg*Wc/2*1e6, color="#444", lw=1.5)
            ax_flow.axvline(sg*Wc/2*1e6, color="#444", lw=1.5)

        # ghost + live trajectory
        ax_flow.plot(x_all*1e6, y_all*1e6,
                      color=DIM, lw=1, alpha=0.3, zorder=2)
        ax_flow.plot(x_all[:fi+1]*1e6, y_all[:fi+1]*1e6,
                      color=p.color, lw=2.2, zorder=3)

        # particle ellipse
        cx = x_all[fi]*1e6; cy = y_all[fi]*1e6
        R_um = p.diameter_um / 2
        a_um, b_um = pe.ShapeEngine.axes_um(eps_now, R_um)
        ax_flow.add_patch(
            Ellipse((cx, cy), width=2*a_um, height=2*b_um,
                    facecolor=p.color, edgecolor="white",
                    lw=2, alpha=0.87, zorder=6)
        )

        # markers
        ax_flow.plot(0, 0, "*", color=YELLOW, ms=16, zorder=9,
                      label="Stagnation")
        th = np.linspace(0, 2*np.pi, 200)
        ax_flow.plot(dev.R_ext*1e6*np.cos(th), dev.R_ext*1e6*np.sin(th),
                      "--", color=ACCENT, lw=1.5, alpha=0.7,
                      label=f"Const. Ω  r ≤ {dev.ext_region_um:.0f} µm")
        ax_flow.axvline(-dev.ext_onset*1e6, color=YELLOW, lw=1.5,
                         ls="--", alpha=0.55, label="Ext. onset")
        sa(ax_flow, "Particle Trajectory (Live)", "x [µm]", "y [µm]")
        ax_flow.legend(fontsize=8, facecolor=BG2, labelcolor=TEXT,
                        loc="upper right")
        ax_flow.set_xlim(-L*1e6, L*1e6); ax_flow.set_ylim(-L*1e6, L*1e6)

        # ── strain vs time ──
        t_ms = (traj["t"] - t_ext) * 1e3
        ax_eps.plot(t_ms, eps_all * 1e4, color=DIM, lw=1.2, alpha=0.4)
        ax_eps.plot(t_ms[:fi+1], eps_all[:fi+1] * 1e4,
                     color=p.color, lw=2.5, zorder=4)
        ax_eps.axvline(0, color=YELLOW, lw=1.5, ls="--",
                        alpha=0.7, label="Ext. onset")
        ax_eps.axhline(d["eeq"]*1e4, color=ACC2, lw=1.5, ls=":",
                        label=f"ε_eq = {d['eeq']:.4f}")
        ax_eps.axvline(t_now_ms, color="white", lw=1.5, alpha=0.85)
        ax_eps.scatter([t_now_ms], [eps_now*1e4],
                        color=p.color, s=80, zorder=7)
        sa(ax_eps,
           f"KV Creep  ε(t)   G₀={p.G0_Pa:.0f} Pa   τ={p.tau_ms:.1f} ms",
           "t from ext. onset [ms]", "ε × 10⁴")
        ax_eps.legend(fontsize=8, facecolor=BG2, labelcolor=TEXT)
        ax_eps.set_xlim(t_ms[0], t_ms[-1])

        # ── zoomed shape ──
        sc = max(R_um * 3.5, 25)
        ax_shape.set_xlim(-sc, sc); ax_shape.set_ylim(-sc, sc)
        ax_shape.set_aspect("equal"); ax_shape.set_facecolor(BG2)
        for sp in ax_shape.spines.values():
            sp.set_edgecolor(BORDER)
        ax_shape.tick_params(colors=TEXT, labelsize=8)
        ax_shape.add_patch(Circle((0, 0), R_um, fill=False,
                                   edgecolor=DIM, lw=1.5, ls="--",
                                   label="Undeformed"))
        ax_shape.add_patch(Ellipse((0, 0), 2*a_um, 2*b_um,
                                    facecolor=p.color, edgecolor="white",
                                    lw=2, alpha=0.75,
                                    label=f"ε = {eps_now:.4f}"))
        ax_shape.annotate("", xy=(0, b_um), xytext=(0, 0),
                           arrowprops=dict(arrowstyle="->", color=ACCENT, lw=2))
        ax_shape.annotate("", xy=(a_um, 0), xytext=(0, 0),
                           arrowprops=dict(arrowstyle="->", color=RED, lw=2))
        ax_shape.text(0, b_um+1.8, f"b = {b_um:.1f} µm",
                       ha="center", color=ACCENT, fontsize=9)
        ax_shape.text(a_um+1.8, 0, f"a = {a_um:.1f} µm",
                       ha="left", color=RED, fontsize=9)
        ax_shape.set_title(f"Particle Shape   ε = {eps_now:.4f}",
                            color=ACCENT, fontsize=11, pad=8)
        ax_shape.legend(fontsize=8, facecolor=BG2, labelcolor=TEXT,
                         loc="upper right")

        fig.suptitle("Real-Time Particle Elongation in Extensional Flow",
                      color=ACCENT, fontsize=12, y=0.99)
        fig.patch.set_facecolor(BG)

        # readout
        self.l_eps.setText(f"ε = {eps_now:.5f}")
        self.l_t.setText(f"t = {t_now_ms:.2f} ms")
        pct = 100 * eps_now / max(d["eeq"], 1e-12)
        self.l_pct.setText(f"{pct:.1f}% of ε_eq")
        self.prog.setValue(int(fi / (N-1) * 100))
        self.cv.draw()

    def _run(self):
        self._precompute()
        ms = max(8, int(25 / self.w_spd.value()))
        self.timer.start(ms)

    def _pause(self): self.timer.stop()

    def _reset(self):
        self.timer.stop(); self._fi = 0
        self._precompute(); self._draw(0)

    def _step(self):
        if not self._data: return
        N    = len(self._data["traj"]["t"])
        step = max(1, int(self.w_spd.value() * 2))
        self._fi = min(self._fi + step, N - 1)
        self._draw(self._fi)
        if self._fi >= N - 1:
            self.timer.stop()


# ═══════════════════════════════════════════════════════════════════
#  TAB 3 — DISEASE DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════

class DiagnosticsTab(QWidget):
    def __init__(self):
        super().__init__()
        self.lib = pe.build_particle_library()
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        ctrl = QWidget(); ctrl.setFixedWidth(320)
        cl   = QVBoxLayout(ctrl); cl.setAlignment(Qt.AlignTop); cl.setSpacing(6)

        t = QLabel("Disease Diagnostic Panel"); t.setObjectName("title"); cl.addWidget(t)
        s = QLabel("Compare mechanical signatures of healthy vs diseased cells.\n"
                   "Tick any combination and choose a plot mode.")
        s.setObjectName("sub"); s.setWordWrap(True); cl.addWidget(s)
        cl.addWidget(sep())

        gb_c = QGroupBox("Select Cell Types  (tick any combination)")
        gc   = QVBoxLayout(gb_c)
        gc.setSpacing(3)
        self.cbs = {}
        on_def = {"RBC — Healthy", "RBC — Malaria (Trophozoite)",
                  "RBC — Malaria (Schizont)", "RBC — Sickle (Deoxy)"}
        for n, p in self.lib.items():
            cb = QCheckBox(n)
            cb.setChecked(n in on_def)
            cb.setToolTip(p.description)
            cb.stateChanged.connect(self.replot)
            gc.addWidget(cb)
            self.cbs[n] = cb
        cl.addWidget(gb_c)

        gb_f = QGroupBox("Flow Conditions")
        gf   = QVBoxLayout(gb_f)
        self.w_om = ParamRow("Strain rate Ω", "s⁻¹",   10, 1000, 234, 1,
            "Higher Ω → more strain → larger separation between cell types.\n"
            "For RBCs use 10–50 s⁻¹ with µ ≈ 1.2 mPa·s.")
        self.w_mu = ParamRow("Fluid viscosity µ", "mPa·s", 1, 500, 110, 1,
            "Paper value: 110 mPa·s.  For RBCs: 1.2 mPa·s.")
        for w in [self.w_om, self.w_mu]:
            gf.addWidget(w); w.changed.connect(self.replot)
        cl.addWidget(gb_f)

        gb_plt = QGroupBox("Plot Mode")
        gp     = QVBoxLayout(gb_plt)
        self.rb = {}
        for lbl in ["Creep curves  ε(t)",
                    "Phenotype map  G vs τ",
                    "Equilibrium strain bar chart",
                    "Stiffness fold-change"]:
            rb = QRadioButton(lbl); rb.toggled.connect(self.replot)
            gp.addWidget(rb); self.rb[lbl] = rb
        list(self.rb.values())[0].setChecked(True)
        cl.addWidget(gb_plt)
        cl.addWidget(QPushButton("Refresh", clicked=self.replot))
        cl.addStretch()
        root.addWidget(ctrl)

        self.cv = MplCanvas(w=11, h=8)
        root.addWidget(self.cv)
        self.replot()

    def _sel(self):
        return [(n, self.lib[n]) for n, cb in self.cbs.items() if cb.isChecked()]

    def replot(self):
        if not hasattr(self, 'cv'): return
        sel = self._sel()
        if not sel: return
        Om   = self.w_om.value()
        fl   = pe.FluidParams(viscosity_mPas=self.w_mu.value())
        mech = pe.MechanicsEngine(fl, Om)

        fig = self.cv.fig; fig.clear()
        ax  = fig.add_subplot(111); ax.set_facecolor(BG2)
        mode = next((k for k, v in self.rb.items() if v.isChecked()), "")

        if "Creep" in mode:
            t_ms = np.linspace(0, 60, 600)
            for n, p in sel:
                if p.use_membrane:
                    G   = (p.G0_mem + p.G1_mem) / p.R
                    alp = p.G1_mem / (p.G0_mem + p.G1_mem)
                    eps = (mech.sigma0/G) * (1-alp*np.exp(-t_ms*1e-3/p.tau_mem))
                else:
                    eps = mech.kv_strain(t_ms*1e-3, p.G0_Pa, p.tau_s)
                ax.plot(t_ms, eps*1e4, color=p.color, lw=2.5,
                         marker=p.marker, markevery=60, ms=8,
                         label=n.split("—")[-1].strip())
                ax.axhline(mech.equilibrium_strain(p)*1e4,
                            color=p.color, ls=":", lw=1, alpha=0.5)
            ax.axvline(0, color=YELLOW, lw=1.5, ls="--",
                        alpha=0.65, label="Ext. onset")
            sa(ax, f"Creep Response   Ω = {Om:.0f} s⁻¹",
               "t from ext. onset [ms]", "ε × 10⁴  (stiffer = less deformation)")

        elif "Phenotype" in mode:
            np.random.seed(7); N = 60
            for n, p in sel:
                G   = (p.G0_mem+p.G1_mem)/p.R if p.use_membrane else p.G0_Pa
                tau = p.tau_mem if p.use_membrane else p.tau_s
                Gs  = G   * (1 + np.random.normal(0, 0.2, N))
                ts  = tau * 1e3 * (1 + np.random.normal(0, 0.15, N))
                ax.scatter(ts, Gs/1e3, color=p.color, s=28, alpha=0.5,
                            marker=p.marker)
                ax.scatter([tau*1e3], [G/1e3], color=p.color, s=200,
                            edgecolors="white", lw=2, marker=p.marker,
                            label=n.split("—")[-1].strip(), zorder=6)
            sa(ax, "Mechanical Phenotype Map",
               "Retardation time τ [ms]", "Effective shear modulus G [kPa]")

        elif "bar" in mode:
            ns, ev, cs = [], [], []
            for n, p in sel:
                ev.append(mech.equilibrium_strain(p) * 1e4)
                ns.append(n.split("—")[-1].strip()[:22])
                cs.append(p.color)
            bars = ax.bar(ns, ev, color=cs, edgecolor="white", width=0.6)
            for b, v in zip(bars, ev):
                ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.02,
                         f"{v:.2f}", ha="center", color=TEXT,
                         fontsize=9, fontweight="bold")
            ax.tick_params(axis="x", labelrotation=12, labelsize=8)
            ax.annotate("Stiffer cells deform LESS  →  diagnostic marker",
                         xy=(0.5, 0.93), xycoords="axes fraction",
                         ha="center", color=YELLOW, fontsize=9,
                         bbox=dict(boxstyle="round", fc=BG2, alpha=0.8))
            sa(ax, f"Equilibrium Strain   Ω = {Om:.0f} s⁻¹",
               "Cell Type", "ε_eq × 10⁴")

        else:   # fold-change
            ref = None
            for n, p in sel:
                if "Healthy" in n:
                    ref = (p.G0_mem+p.G1_mem)/p.R if p.use_membrane else p.G0_Pa
                    break
            if ref is None:
                ref = (list(sel)[0][1].G0_Pa)
            ns, fc, cs = [], [], []
            for n, p in sel:
                G = (p.G0_mem+p.G1_mem)/p.R if p.use_membrane else p.G0_Pa
                ns.append(n.split("—")[-1].strip()[:24])
                fc.append(G / ref); cs.append(p.color)
            ax.barh(ns, fc, color=cs, edgecolor="white", height=0.5)
            ax.axvline(1, color="white", lw=2, ls="--", alpha=0.7)
            for i, (v, c) in enumerate(zip(fc, cs)):
                ax.text(v+0.1, i, f"{v:.1f}×", va="center",
                         color=c, fontsize=10, fontweight="bold")
            sa(ax, "Stiffness Fold-Change vs Healthy Reference",
               "G / G_healthy", "")

        ax.legend(fontsize=8, facecolor=BG2, labelcolor=TEXT)
        fig.patch.set_facecolor(BG)
        self.cv.redraw()


# ═══════════════════════════════════════════════════════════════════
#  TAB 4 — PARAMETER SWEEP
# ═══════════════════════════════════════════════════════════════════

class SweepTab(QWidget):
    def __init__(self):
        super().__init__()
        self.lib = pe.build_particle_library()
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)

        ctrl = QWidget(); ctrl.setFixedWidth(310)
        cl   = QVBoxLayout(ctrl); cl.setAlignment(Qt.AlignTop); cl.setSpacing(6)

        t = QLabel("Parameter Sweep Explorer"); t.setObjectName("title"); cl.addWidget(t)
        s = QLabel("Sweep one variable across a range and plot\nthe diagnostic output vs that variable.")
        s.setObjectName("sub"); s.setWordWrap(True); cl.addWidget(s)
        cl.addWidget(sep())

        gb_sw = QGroupBox("Which Parameter to Sweep")
        gsw   = QVBoxLayout(gb_sw)
        self.cmb_sw = QComboBox()
        for lbl in ["Strain Rate Ω [s⁻¹]",
                    "Fluid Viscosity µ [mPa·s]",
                    "Elastic Modulus G₀ [Pa]",
                    "Retardation Time τ [ms]"]:
            self.cmb_sw.addItem(lbl)
        gsw.addWidget(QLabel("Sweep:")); gsw.addWidget(self.cmb_sw)
        self.w_lo = ParamRow("Min",    "", 1, 100000,   50, 0)
        self.w_hi = ParamRow("Max",    "", 1, 100000, 1000, 0)
        self.w_np = ParamRow("Points", "", 3,    200,   40, 0)
        for w in [self.w_lo, self.w_hi, self.w_np]:
            gsw.addWidget(w)
        cl.addWidget(gb_sw)

        gb_fx = QGroupBox("Fixed (Non-Swept) Parameters")
        gfx   = QVBoxLayout(gb_fx)
        self.w_G0f  = ParamRow("G₀",   "Pa",    10, 50000, 1723, 0)
        self.w_tauf = ParamRow("τ",     "ms",   0.1,   200,  6.7, 1)
        self.w_omf  = ParamRow("Ω",     "s⁻¹",  10,   800,  234, 1)
        self.w_muf  = ParamRow("µ",     "mPa·s", 1,   500,  110, 1)
        for w in [self.w_G0f, self.w_tauf, self.w_omf, self.w_muf]:
            gfx.addWidget(w)
        cl.addWidget(gb_fx)

        gb_ref = QGroupBox("Reference Cell (for comparison line)")
        gref   = QVBoxLayout(gb_ref)
        self.cmb_ref = QComboBox()
        for n in self.lib:
            self.cmb_ref.addItem(n)
        gref.addWidget(self.cmb_ref)
        cl.addWidget(gb_ref)

        gb_out = QGroupBox("Output Metric")
        go     = QVBoxLayout(gb_out)
        self.rb_eeq = QRadioButton("Equilibrium strain  ε_eq")
        self.rb_eeq.setChecked(True)
        self.rb_t90 = QRadioButton("Time to 90% of ε_eq  [ms]")
        self.rb_sep = QRadioButton("Strain contrast ratio  ε_custom / ε_ref")
        for rb in [self.rb_eeq, self.rb_t90, self.rb_sep]:
            go.addWidget(rb)
        cl.addWidget(gb_out)

        cl.addWidget(QPushButton("Run Sweep", clicked=self.run_sweep))
        cl.addStretch()
        root.addWidget(ctrl)

        self.cv = MplCanvas(w=11, h=8)
        root.addWidget(self.cv)

    def run_sweep(self):
        if not hasattr(self, 'cv'): return
        sw_name = self.cmb_sw.currentText()
        sv  = np.linspace(self.w_lo.value(), self.w_hi.value(),
                           int(self.w_np.value()))
        G0f = self.w_G0f.value()
        tauf = self.w_tauf.value() * 1e-3
        Omf  = self.w_omf.value()
        muf  = self.w_muf.value() * 1e-3

        ref_p = self.lib.get(self.cmb_ref.currentText(),
                              list(self.lib.values())[0])
        r1, r2 = [], []
        for sv_i in sv:
            G0, tau, Om, mu = G0f, tauf, Omf, muf
            if "Ω" in sw_name:                 Om  = sv_i
            elif "µ" in sw_name:               mu  = sv_i * 1e-3
            elif "G₀" in sw_name:              G0  = sv_i
            elif "τ" in sw_name:               tau = sv_i * 1e-3

            fl   = pe.FluidParams(viscosity_mPas=mu * 1e3)
            mech = pe.MechanicsEngine(fl, Om)
            p_c  = pe.ParticleParams("C", 25, "#78909C", "o",
                                      G0_Pa=G0, tau_ms=tau*1e3)
            if self.rb_eeq.isChecked():
                r1.append(mech.equilibrium_strain(p_c) * 1e4)
                r2.append(mech.equilibrium_strain(ref_p) * 1e4)
            elif self.rb_t90.isChecked():
                r1.append(mech.time_to_pct(p_c) * 1e3)
                r2.append(mech.time_to_pct(ref_p) * 1e3)
            else:
                e1 = mech.equilibrium_strain(p_c)
                e2 = mech.equilibrium_strain(ref_p)
                r1.append(e1 / max(e2, 1e-12))
                r2.append(1.0)

        fig = self.cv.fig; fig.clear()
        ax  = fig.add_subplot(111); ax.set_facecolor(BG2)
        ax.plot(sv, r1, color=ACCENT, lw=2.5, marker="o", ms=5,
                 label="Custom / KV particle")
        ax.plot(sv, r2, color=RED,    lw=2.5, marker="s", ms=5, ls="--",
                 label=self.cmb_ref.currentText().split("—")[-1].strip())

        yl = ("ε_eq × 10⁴" if self.rb_eeq.isChecked()
              else "Time to 90% ε_eq [ms]" if self.rb_t90.isChecked()
              else "Strain contrast  ε_custom / ε_ref")
        sa(ax, f"Parameter Sweep:  {sw_name}", sw_name, yl)
        ax.legend(fontsize=10, facecolor=BG2, labelcolor=TEXT)
        fig.patch.set_facecolor(BG)
        self.cv.redraw()


# ═══════════════════════════════════════════════════════════════════
#  TAB 5 — METHOD COMPARISON
# ═══════════════════════════════════════════════════════════════════

class MethodTab(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        t = QLabel("Cross-Slot Creep vs Existing Techniques")
        t.setObjectName("title"); lay.addWidget(t)
        self.cv = MplCanvas(w=14, h=5)
        lay.addWidget(self.cv)
        txt = QTextEdit(); txt.setReadOnly(True)
        txt.setMaximumHeight(210); lay.addWidget(txt)
        self._draw(); self._fill(txt)

    def _draw(self):
        M = pe.EXISTING_METHODS
        names, tp, acc, cost, cols = [], [], [], [], []
        for k, v in M.items():
            names.append(v["full_name"].replace(" (This Toolkit)", " ★"))
            tp.append(v["throughput"]); acc.append(v["accuracy"])
            cost.append(v["cost_usd"]); cols.append(v["color"])

        fig = self.cv.fig; fig.patch.set_facecolor(BG)
        gs  = GridSpec(1, 3, figure=fig, wspace=0.4,
                       left=0.05, right=0.97, top=0.85, bottom=0.30)

        for idx, (data, lbl, log) in enumerate([
            (tp,   "Throughput [cells/sec]",  True),
            (acc,  "Accuracy [%]",             False),
            (cost, "Device Cost [USD]",         True),
        ]):
            ax = fig.add_subplot(gs[idx])
            bars = ax.barh(names, data, color=cols, edgecolor=BORDER, height=0.6)
            # highlight cross-slot
            for b, c in zip(bars, cols):
                if c == "#00E5FF":
                    b.set_edgecolor("white"); b.set_linewidth(2.5)
            if log: ax.set_xscale("log")
            sa(ax, lbl, "", "")
            ax.tick_params(axis="y", labelsize=7, colors=TEXT)
            ax.tick_params(axis="x", colors=TEXT)
            if idx > 0:
                ax.set_yticklabels([])
            else:
                ax.set_yticklabels(names, fontsize=7)

        fig.suptitle("★ = Cross-Slot Creep (this toolkit)",
                      color=ACCENT, fontsize=10)
        self.cv.draw()

    def _fill(self, txt):
        M = pe.EXISTING_METHODS
        html = """<style>
        body{background:#1a1a2e;color:#E0E0E0;font-family:monospace;font-size:12px;}
        table{width:100%;border-collapse:collapse;}
        th{background:#263238;color:#FFD600;padding:6px;text-align:left;}
        td{padding:5px 8px;border-bottom:1px solid #2a2a3e;}
        .hl{background:#002233;}
        </style><table>
        <tr><th>Method</th><th>Contact?</th><th>Min Detectable Fold</th>
            <th>Sample Vol.</th><th>Key Note</th></tr>"""
        for k, v in M.items():
            hl = 'class="hl"' if k == "Cross-Slot Creep" else ""
            html += (f'<tr {hl}><td><b>{v["full_name"]}</b></td>'
                     f'<td>{"Yes ⚠" if v["contact"] else "No ✓"}</td>'
                     f'<td>{v["detect_fold"]:.1f}×</td>'
                     f'<td>{v["sample_uL"]} µL</td>'
                     f'<td>{v["notes"]}</td></tr>')
        html += """</table><br>
<b style='color:#00E5FF'>Why cross-slot creep is uniquely powerful:</b><br>
<span style='color:#4CAF50'>✓ Gives TRUE analytical G₀, τ, η — no calibration curve needed (only this method)</span><br>
<span style='color:#4CAF50'>✓ Non-contact, label-free, Re &lt; 0.1 → Stokes flow → clean analytical model</span><br>
<span style='color:#4CAF50'>✓ Device ~$5 k (PDMS soft lithography) vs $200 k for optical tweezers</span><br>
<span style='color:#4CAF50'>✓ Only 5 µL sample — critical for rare/precious clinical samples</span><br>
<span style='color:#FFD600'>⚠ Throughput 1–2/sec — improvable with upstream inertial pre-focusing</span><br>
<span style='color:#FFD600'>⚠ Needs approximately spherical particles (RBCs need osmotic pre-sphering)</span>"""
        txt.setHtml(html)


# ═══════════════════════════════════════════════════════════════════
#  TAB 6 — PHYSICS REFERENCE
# ═══════════════════════════════════════════════════════════════════

PHYSICS_HTML = """
<style>
body{background:#1a1a2e;color:#E0E0E0;font-family:'Segoe UI',Arial;
     font-size:13px;line-height:1.8;padding:8px;}
h2{color:#00E5FF;border-bottom:1px solid #2a2a3e;padding-bottom:6px;margin-top:22px;}
h3{color:#FF9800;margin-top:16px;}
code{background:#0f1117;color:#4CAF50;padding:2px 6px;border-radius:3px;
     font-family:'Menlo','Consolas',monospace;}
.eq{background:#0f1117;border-left:4px solid #00E5FF;padding:10px 18px;
    margin:10px 0;font-family:'Menlo','Consolas',monospace;
    font-size:14px;color:#FFD600;}
.ass{background:#0f1117;border-left:4px solid #FF9800;padding:8px 14px;margin:6px 0;}
.ok{color:#4CAF50;} .warn{color:#FFD600;}
table{border-collapse:collapse;width:100%;margin:10px 0;}
th{background:#263238;color:#FFD600;padding:7px;text-align:left;}
td{padding:6px 10px;border-bottom:1px solid #2a2a3e;}
</style>

<h2>Complete Physics Reference</h2>
<p>Every equation used in this toolkit, every assumption, every limitation.
Read this before modifying the model.</p>

<h2>1. The Cross-Slot Flow Field</h2>

<h3>1.1 Ideal Planar Extensional Flow  [Eq. 1]</h3>
<div class="eq">v = Ω(−x î + y ĵ)</div>
<p>Ω [s⁻¹] = extensional strain rate, constant in the central r ≤ 100 µm region.<br>
x = inlet direction (compression); y = outlet direction (stretching).</p>

<div class="ass">
<b>⚠ A1 — Incompressible Newtonian carrier fluid.</b><br>
Valid: 0.85% methylcellulose is Newtonian at the low shear rates in the ext. zone
(confirmed by paper rheometry, Fig S1).  If you use a non-Newtonian carrier,
you must replace µ with the local shear-rate-dependent viscosity η(γ̇).
</div>

<div class="ass">
<b>⚠ A2 — 2-D planar flow (no z-dependence).</b><br>
Validated by PIV z-sweeps: Ω constant within ±5% over ±20 µm of mid-height (Fig S5).
For channels with aspect ratio H/W far from 1, a correction factor is needed.
</div>

<h3>1.2 Velocity Magnitude  [Eq. 2]</h3>
<div class="eq">|v| = Ω·r     where  r = √(x² + y²)</div>
<p>Linear relationship: slope of |v| vs r gives Ω directly from PIV.</p>

<h3>1.3 Reynolds Number (validity check)</h3>
<div class="eq">Re = ρ·U·W / µ     (must be ≪ 1)</div>
<p>Paper: Re = 0.061–0.088 ✓.  The toolkit shows Re live with a colour indicator.</p>

<h2>2. Particle Trajectory  [Eq. 3–4]</h2>
<div class="eq">dx/dt = −Ω·x(t)
dy/dt = +Ω·y(t)
→ x(t) = x₀·exp(−Ω·t)
   y(t) = y₀·exp(+Ω·t)
→ x·y = x₀·y₀ = const   (right hyperbola)</div>

<div class="ass">
<b>⚠ A3 — Particle velocity = fluid velocity (Stokes number ≈ 0).</b><br>
St = ρ_p d² Ω / (18µ) ≪ 1.
40 µm agarose at Ω = 235 s⁻¹: St ≈ 2×10⁻³ ✓<br>
RBC (8 µm) at Ω = 20 s⁻¹, µ = 1.2 mPa·s: St ≈ 0.01 ✓
</div>

<h2>3. Applied Stress  [Murata 1981]</h2>
<div class="eq">σ₀ = (5/2)·µ·Ω</div>
<p>Deviatoric stress at the equator of an elastic sphere at the stagnation point.
Derived from Lamb's exact Stokes-flow solution around an elastic sphere.
The factor 5/2 is analogous to Einstein's viscosity correction for rigid spheres.</p>

<div class="ass">
<b>⚠ A4 — Particle much smaller than the extensional flow region.</b><br>
r_particle ≪ R_ext.  Paper: 25–50 µm particles in 100 µm const-Ω zone ✓<br>
Wall corrections are O(d/W)³ ≈ 0.1% — negligible for d/W &lt; 0.2.
</div>

<h2>4. Kelvin-Voigt Model  (agarose, leukocytes)  [Eq. 6]</h2>
<div class="eq">σ = G₀·ε + η·(dε/dt)       [constitutive]
ε(t) = (σ₀/G₀)·(1 − exp(−t/τ))     [creep solution]
τ = η/G₀</div>

<table>
<tr><th>Symbol</th><th>Unit</th><th>Meaning</th><th>Agarose 0.5%</th></tr>
<tr><td>G₀</td><td>Pa</td><td>Elastic stiffness (spring)</td><td>1250–2250</td></tr>
<tr><td>τ</td><td>ms</td><td>Retardation time — time to 63% ε_eq</td><td>5–10</td></tr>
<tr><td>η = G₀τ</td><td>Pa·s</td><td>Dashpot viscosity</td><td>8–20</td></tr>
<tr><td>ε_eq = σ₀/G₀</td><td>—</td><td>Equilibrium strain at t→∞</td><td>0.01–0.05</td></tr>
</table>

<div class="ass">
<b>⚠ A5 — Linear viscoelasticity, small strains (ε &lt; 0.1).</b><br>
Paper strains: 0.01–0.05 ✓.
For ε &gt; 0.1, use Neo-Hookean (Mooney-Rivlin) model.
</div>

<h2>5. SLS Membrane Model  (RBCs)</h2>
<p>RBCs are thin biconcave shells; their mechanics is governed by the 2-D
spectrin membrane.  Membrane shear modulus G_s [N/m] is a surface property.</p>
<div class="eq">G_eff = (G₀_mem + G₁_mem) / R    [converts 2-D → 3-D]
ε(t) = (σ₀/G_eff)·(1 − α·exp(−t/τ_SLS))
α = G₁/(G₀+G₁)</div>

<table>
<tr><th>Cell Type</th><th>G_s [µN/m]</th><th>vs Healthy</th><th>Reference</th></tr>
<tr><td>Healthy RBC</td><td>2.5</td><td>1×</td>
    <td>Suresh 2006; Hochmuth & Waugh 1987</td></tr>
<tr><td>Malaria (trophozoite)</td><td>16</td><td>~6×</td>
    <td>Mills et al. 2004; Suresh et al. 2005</td></tr>
<tr><td>Malaria (schizont)</td><td>55</td><td>~20×</td>
    <td>Diez-Silva et al. 2010</td></tr>
<tr><td>Sickle cell (deoxy)</td><td>8</td><td>~3×</td>
    <td>Brandão et al. 2003</td></tr>
</table>

<div class="ass">
<b>⚠ RBC FLOW CONDITIONS:</b>  Use µ ≈ 1.2 mPa·s (plasma or dilute buffer)
and Ω ≈ 10–50 s⁻¹.  The default 110 mPa·s / 234 s⁻¹ settings are for
agarose calibration particles.  The Physics Reference tab always shows the
relevant values for each cell type.
</div>

<h2>6. Diagnostic Readout — Inverting for G₀</h2>
<div class="eq">G₀ = (5µΩ/2) / ε_eq     ← analytical, no calibration</div>
<p>Measuring ε_eq (plateau strain) + knowing µ (rheometry) and Ω (PIV)
gives G₀ directly.  This is the fundamental advantage over empirical methods.</p>

<h2>7. Taylor Deformation Parameter</h2>
<div class="eq">ε = (b − a) / (b + a)     [Taylor 1934]
a = R(1−ε),   b = R(1+ε)    (volume-conserving, small strain)</div>

<h2>8. Limitations & Improvement Paths</h2>
<ul>
<li><span class="warn">Non-spherical cells:</span>
    Pre-sphere RBCs with osmotic shock; or implement ellipsoidal capsule
    model (boundary integral method, Pozrikidis 2003).</li>
<li><span class="warn">Wall effects:</span>
    Faxén correction O(d/W)³ for particles with d/W &gt; 0.2.</li>
<li><span class="warn">3-D flow variations:</span>
    Add z-dependent Ω from a 3-D Stokes solver (FEniCS, OpenFOAM).</li>
<li><span class="warn">Large strains:</span>
    Replace KV with Neo-Hookean or Skalak membrane model.</li>
<li><span class="ok">Multi-Ω measurement:</span>
    Run the same cell at N flow rates → over-determined G₀, τ fit.</li>
<li><span class="ok">Higher throughput:</span>
    Add Dean-flow inertial pre-aligner upstream → centred fraction
    25% → &gt;80% (see Di Carlo et al. 2007).</li>
</ul>

<h2>9. References</h2>
<ul>
<li>Mamaghani & Dahl (2024).  bioRxiv doi:10.1101/2024.08.07.607090</li>
<li>Murata (1981).  J Phys Soc Jpn 50, 1009.</li>
<li>Suresh (2006).  Acta Materialia 55, 3989.</li>
<li>Mills et al. (2004).  Mech Chem Biosyst.</li>
<li>Diez-Silva et al. (2010).  MRS Bull 35, 382.</li>
<li>Brandão et al. (2003).  Eur Biophys J.</li>
<li>Gossett et al. (2012).  PNAS 109, 7630.</li>
<li>Otto et al. (2015).  Nature Methods 12, 199.</li>
<li>Sorrells et al. (2023).  Diagnostics 13, 1435.</li>
</ul>
"""


class PhysicsRefTab(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        t = QLabel("Physics Reference — Equations, Assumptions & Literature")
        t.setObjectName("title"); lay.addWidget(t)
        sc = QScrollArea(); sc.setWidgetResizable(True)
        w  = QWidget(); wl = QVBoxLayout(w)
        te = QTextEdit(); te.setReadOnly(True); te.setHtml(PHYSICS_HTML)
        wl.addWidget(te); sc.setWidget(w); lay.addWidget(sc)


# ═══════════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "Cross-Slot Microfluidic Mechanical Biomarker Toolkit")
        self.setMinimumSize(1300, 840)
        self.setStyleSheet(STYLE)
        self.statusBar().showMessage(
            f"Qt backend: {_QT}  |  "
            "Based on Mamaghani & Dahl (2024)  |  "
            "RBC models: Suresh 2006, Mills 2004, Diez-Silva 2010")
        self.statusBar().setStyleSheet(
            f"color:{DIM};background:{BG2};font-size:11px;")

        tabs = QTabWidget()
        tabs.addTab(FlowFieldTab(),   "🌊  Flow Field")
        tabs.addTab(CreepTab(),        "🎬  Creep (Animated)")
        tabs.addTab(DiagnosticsTab(),  "🏥  Disease Dx")
        tabs.addTab(SweepTab(),        "📊  Parameter Sweep")
        tabs.addTab(MethodTab(),       "⚖   Method Comparison")
        tabs.addTab(PhysicsRefTab(),   "📖  Physics Reference")
        self.setCentralWidget(tabs)


# ═══════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════

def main():
    # macOS: set before QApplication is created
    if sys.platform == "darwin":
        os.environ.setdefault("QT_MAC_WANTS_LAYER", "1")

    app = QApplication(sys.argv)   # sys.argv is required on macOS
    app.setStyle("Fusion")

    pal = QPalette()
    pal.setColor(QPalette.Window,     QColor(BG))
    pal.setColor(QPalette.WindowText, QColor(TEXT))
    pal.setColor(QPalette.Base,       QColor(BG2))
    pal.setColor(QPalette.Text,       QColor(TEXT))
    pal.setColor(QPalette.Button,     QColor(BG2))
    pal.setColor(QPalette.ButtonText, QColor(TEXT))
    if _QT == "PyQt5":
        pal.setColor(QPalette.Background, QColor(BG))
    app.setPalette(pal)

    win = MainWindow()
    win.show()
    win.raise_()        # bring to front on macOS
    win.activateWindow()

    sys.exit(app.exec() if _QT == "PySide6" else app.exec_())


if __name__ == "__main__":
    main()