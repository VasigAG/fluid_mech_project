Cross-Slot Microfluidic Mechanical Biomarker Research Toolkit
=============================================================
Based on: Mamaghani & Dahl (2024), bioRxiv 10.1101/2024.08.07.607090

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INSTALL (one-time, pick ONE option)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

macOS (recommended):
  pip install PySide6 matplotlib scipy numpy

macOS alternative / Linux / Windows:
  pip install PyQt5 matplotlib scipy numpy

The app auto-detects which Qt binding you have. PySide6 has
better native macOS window management.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
RUN
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  python main_gui.py

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THE 6 TABS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  1. Flow Field        Sliders for Ω, µ, W — live velocity/streamline plot
  2. Creep (Animated)  Press ▶ Run — watch particle deform in real time
  3. Disease Dx        Tick cell types, choose plot mode, see diagnostic output
  4. Parameter Sweep   Sweep Ω / µ / G₀ / τ across a range
  5. Method Comparison Cross-slot vs AFM / tweezers / RT-DC / inertial µF
  6. Physics Reference All equations, every assumption, full literature list

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
IMPORTANT: RBC vs AGAROSE CONDITIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Default sliders are for AGAROSE calibration (paper conditions):
  µ = 110 mPa·s,  Ω = 234 s⁻¹

For RED BLOOD CELL experiments, use:
  µ ≈ 1.2 mPa·s  (blood plasma / dilute buffer)
  Ω ≈ 10–50 s⁻¹

This gives realistic RBC strains (~0.03–0.04 for healthy).

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXTENDING THE TOOLKIT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• Add new cell types: edit build_particle_library() in physics_engine.py
• Add new mechanical models: add methods to MechanicsEngine class
• Use physics standalone in Jupyter:
    import sys; sys.path.insert(0, '/path/to/toolkit')
    import physics_engine as pe
    dev  = pe.DeviceParams(flow_rate_mL_hr=6.5)
    fl   = pe.FluidParams(viscosity_mPas=1.2)
    flow = pe.FlowField(dev, fl)
    traj = pe.compute_trajectory(-400, 2.0, flow.Omega, dev)
    mech = pe.MechanicsEngine(fl, flow.Omega)
    ...
