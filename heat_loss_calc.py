"""
heat_loss_calc.py
===================================================================
Downstream gas temperature after X metres of pipe / duct.

Physical model (no lumped short-cuts):
    Hot gas flows inside a pipe and loses heat to the ambient through a
    series of thermal resistances, evaluated PER UNIT LENGTH:

        gas  --R_i-->  inner wall  --R_wall-->  outer wall
             --R_ins--> insulation surface  --R_o-->  ambient

      R_i    inside forced convection      1 / (h_i * pi * D_i)
      R_wall pipe-wall conduction          ln(D_o/D_i) / (2*pi*k_wall)
      R_ins  insulation conduction         ln(D_ins/D_o) / (2*pi*k_ins)   (0 if bare)
      R_o    outside convection+radiation  1 / (h_o * pi * D_surface)

    The gas cools along the pipe according to the energy balance

        m_dot * cp * dT/dx = - q'(x) ,     q' = (T_gas - T_amb) / R_total

    Two things are handled properly rather than assumed constant:
      * Gas properties (cp, mu, k, Pr, rho) vary with temperature -> re-evaluated
        at every integration step from an air property table + ideal-gas density.
      * The outer-surface temperature is UNKNOWN (radiation & natural convection
        depend on it) -> solved by fixed-point iteration at every step.

    Integration is RK4 with many steps, so the exponential decay is captured
    exactly even as U changes along the length.

This module exposes `solve(**inputs)` so it can be driven from a GUI
(see app.py for a Streamlit front-end) as well as run standalone:
    python heat_loss_calc.py
===================================================================
"""

import math

# ==================================================================
# 1) DEFAULT INPUTS  -- used when running this file directly, and as
#    the default values shown in the Streamlit app.
# ==================================================================
DEFAULT_INPUTS = dict(
    # ---- Geometry ---------------------------------------------------
    D_inner=0.450,            # pipe inner diameter                     [m]
    wall_thickness=0.006,     # pipe wall thickness                     [m]
    k_wall=50.0,              # pipe wall thermal conductivity (steel)  [W/m.K]

    insulation_on=True,      # True = insulated, False = bare pipe
    insul_thickness=0.100,    # insulation thickness (used if on)       [m]
    k_insulation=0.045,       # insulation conductivity (mineral wool)  [W/m.K]

    emissivity=0.80,          # emissivity of outermost radiating surface [-]

    # ---- Flow --------------------------------------------------------
    vol_flow_m3h=10000.0,     # volumetric flow rate                    [m^3/h]
    flow_ref_temp_C=300.0,    # temperature at which vol_flow is quoted [degC]
    pressure_Pa=101325.0,     # static pressure of the gas              [Pa]

    # ---- Conditions ----------------------------------------------------
    T_inlet_C=300.0,          # gas temperature at pipe inlet           [degC]
    T_ambient_C=25.0,         # surrounding air temperature             [degC]
    pipe_length_X=180.0,       # length of pipe run to evaluate          [m]

    # ---- Outside heat-transfer options ---------------------------------
    orientation="horizontal",
    h_forced_extra=0.0,       # extra external convection (fan-stirred room) [W/m^2.K]

    # ---- Gas property option --------------------------------------------
    cp_override=None,         # [J/kg.K] or None to use the air table

    # ---- Numerics --------------------------------------------------------
    n_steps=2000,
    profile_rows=12,
)

# ==================================================================
# 2) GAS PROPERTIES  (air, 1 atm; density via ideal gas at actual P,T)
# ==================================================================
# Columns: T[K], cp[J/kg.K], mu[Pa.s], k[W/m.K], Pr[-]
_AIR = [
    (250, 1006.0, 1.60e-5, 0.0223, 0.720),
    (300, 1007.0, 1.85e-5, 0.0263, 0.707),
    (350, 1009.0, 2.08e-5, 0.0300, 0.700),
    (400, 1014.0, 2.30e-5, 0.0338, 0.690),
    (450, 1021.0, 2.51e-5, 0.0373, 0.686),
    (500, 1030.0, 2.70e-5, 0.0407, 0.684),
    (550, 1040.0, 2.88e-5, 0.0439, 0.683),
    (600, 1051.0, 3.05e-5, 0.0469, 0.685),
    (650, 1063.0, 3.21e-5, 0.0497, 0.687),
    (700, 1075.0, 3.37e-5, 0.0524, 0.690),
    (750, 1087.0, 3.52e-5, 0.0549, 0.693),
    (800, 1099.0, 3.66e-5, 0.0573, 0.697),
    (850, 1110.0, 3.80e-5, 0.0596, 0.700),
    (900, 1121.0, 3.93e-5, 0.0620, 0.704),
]
R_SPECIFIC_AIR = 287.0        # [J/kg.K]
SIGMA          = 5.670e-8     # Stefan-Boltzmann [W/m^2.K^4]
G              = 9.81         # [m/s^2]


def _interp(x, table, col):
    """Linear interpolation (with flat extrapolation) of column `col` vs T[K]."""
    xs = [row[0] for row in table]
    ys = [row[col] for row in table]
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            f = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + f * (ys[i + 1] - ys[i])
    return ys[-1]


def gas_props(T_K, P_Pa, cp_override=None):
    """Return dict of gas properties at temperature T_K and pressure P_Pa."""
    cp = cp_override if cp_override is not None else _interp(T_K, _AIR, 1)
    mu = _interp(T_K, _AIR, 2)
    k  = _interp(T_K, _AIR, 3)
    Pr = _interp(T_K, _AIR, 4)
    rho = P_Pa / (R_SPECIFIC_AIR * T_K)          # ideal gas
    return {"cp": cp, "mu": mu, "k": k, "Pr": Pr, "rho": rho}


# ==================================================================
# 3) HEAT-TRANSFER CORRELATIONS
# ==================================================================
def h_internal(m_dot, D_i, T_gas_K, P_Pa, cp_override=None):
    """Inside forced-convection coefficient [W/m^2.K].
    Gnielinski for turbulent flow; laminar Nu=3.66 below Re=2300."""
    p = gas_props(T_gas_K, P_Pa, cp_override)
    # Re = rho*v*D/mu = 4*m_dot / (pi*D*mu)   (independent of density form)
    Re = 4.0 * m_dot / (math.pi * D_i * p["mu"])
    Pr = p["Pr"]
    if Re < 2300.0:
        Nu = 3.66                                # laminar, const wall T
    else:
        f = (0.790 * math.log(Re) - 1.64) ** -2  # Petukhov friction factor
        Nu = (f / 8.0) * (Re - 1000.0) * Pr / (
            1.0 + 12.7 * math.sqrt(f / 8.0) * (Pr ** (2.0 / 3.0) - 1.0))
    h = Nu * p["k"] / D_i
    return h, Re


def h_natural_horizontal(T_s_K, T_amb_K, D_o, P_Pa, cp_override=None):
    """Natural-convection coefficient for a horizontal cylinder [W/m^2.K]
    using the Churchill-Chu correlation. Properties at the film temperature."""
    if abs(T_s_K - T_amb_K) < 1e-6:
        return 0.0
    T_film = 0.5 * (T_s_K + T_amb_K)
    p = gas_props(T_film, P_Pa, cp_override)
    nu = p["mu"] / p["rho"]
    alpha = p["k"] / (p["rho"] * p["cp"])
    beta = 1.0 / T_film
    Ra = G * beta * abs(T_s_K - T_amb_K) * D_o ** 3 / (nu * alpha)
    Pr = p["Pr"]
    Nu = (0.60 + 0.387 * Ra ** (1.0 / 6.0) /
          (1.0 + (0.559 / Pr) ** (9.0 / 16.0)) ** (8.0 / 27.0)) ** 2
    return Nu * p["k"] / D_o


def h_radiation(T_s_K, T_amb_K, eps):
    """Linearised radiation coefficient [W/m^2.K]."""
    return eps * SIGMA * (T_s_K ** 2 + T_amb_K ** 2) * (T_s_K + T_amb_K)


# ==================================================================
# 4) PER-LENGTH HEAT LOSS  (solve unknown surface temperature)
# ==================================================================
def heat_loss_per_length(T_gas_K, T_amb_K, m_dot, geom, P_Pa, orientation,
                          cp_override=None):
    """Return (q' [W/m], T_surface_K, diagnostics) at a given gas temperature.
    Iterates because the outside coefficient depends on surface temperature."""
    D_i   = geom["D_i"]
    D_o   = geom["D_o"]          # pipe outer diameter
    D_srf = geom["D_srf"]        # outermost radiating surface diameter

    # --- fixed resistances (per unit length) ---
    h_i, Re = h_internal(m_dot, D_i, T_gas_K, P_Pa, cp_override)
    R_i   = 1.0 / (h_i * math.pi * D_i)
    R_wall = math.log(D_o / D_i) / (2.0 * math.pi * geom["k_wall"])
    if geom["insul"]:
        R_ins = math.log(D_srf / D_o) / (2.0 * math.pi * geom["k_ins"])
    else:
        R_ins = 0.0
    R_series_in = R_i + R_wall + R_ins   # everything up to the outer surface

    # --- iterate on outer-surface temperature ---
    T_s = 0.5 * (T_gas_K + T_amb_K)      # initial guess
    h_conv = 0.0
    h_o = 0.0
    R_tot = R_series_in
    for _ in range(60):
        h_conv = h_natural_horizontal(T_s, T_amb_K, D_srf, P_Pa, cp_override) \
                 if orientation == "horizontal" else 0.0
        h_rad = h_radiation(T_s, T_amb_K, geom["eps"])
        h_o = h_conv + h_rad + geom["h_forced"]
        R_o = 1.0 / (h_o * math.pi * D_srf)
        R_tot = R_series_in + R_o
        q = (T_gas_K - T_amb_K) / R_tot          # W per metre
        T_s_new = T_amb_K + q * R_o              # surface temp from heat balance
        if abs(T_s_new - T_s) < 1e-4:
            T_s = T_s_new
            break
        T_s = 0.5 * (T_s + T_s_new)              # damped update
    diag = {"h_i": h_i, "Re": Re, "h_conv": h_conv, "h_rad": h_rad,
            "h_o": h_o, "R_tot": R_tot, "U_per_len": 1.0 / R_tot}
    return q, T_s, diag


# ==================================================================
# 5) MARCH ALONG THE PIPE  (RK4)
# ==================================================================
def dTdx(T_gas_K, T_amb_K, m_dot, geom, P_Pa, orientation, cp_override=None):
    q, _, _ = heat_loss_per_length(T_gas_K, T_amb_K, m_dot, geom, P_Pa,
                                    orientation, cp_override)
    cp = cp_override if cp_override is not None else _interp(T_gas_K, _AIR, 1)
    return -q / (m_dot * cp)


def solve(**inputs):
    """Run the full model. Any key in DEFAULT_INPUTS may be overridden via
    keyword argument. Returns a dict with summary numbers, the distance/gas/
    skin-temperature arrays, and a profile table (list of row dicts)."""
    cfg = dict(DEFAULT_INPUTS)
    cfg.update(inputs)

    D_inner         = cfg["D_inner"]
    wall_thickness  = cfg["wall_thickness"]
    k_wall          = cfg["k_wall"]
    insulation_on   = cfg["insulation_on"]
    insul_thickness = cfg["insul_thickness"]
    k_insulation    = cfg["k_insulation"]
    emissivity      = cfg["emissivity"]
    vol_flow_m3h    = cfg["vol_flow_m3h"]
    flow_ref_temp_C = cfg["flow_ref_temp_C"]
    pressure_Pa     = cfg["pressure_Pa"]
    T_inlet_C       = cfg["T_inlet_C"]
    T_ambient_C     = cfg["T_ambient_C"]
    pipe_length_X   = cfg["pipe_length_X"]
    orientation     = cfg["orientation"]
    h_forced_extra  = cfg["h_forced_extra"]
    cp_override     = cfg["cp_override"]
    n_steps         = int(cfg["n_steps"])
    profile_rows    = int(cfg["profile_rows"])

    # unit conversions
    T_in  = T_inlet_C + 273.15
    T_amb = T_ambient_C + 273.15
    T_ref = flow_ref_temp_C + 273.15

    # geometry
    D_o = D_inner + 2.0 * wall_thickness
    if insulation_on:
        D_srf = D_o + 2.0 * insul_thickness
    else:
        D_srf = D_o
    geom = {"D_i": D_inner, "D_o": D_o, "D_srf": D_srf,
            "k_wall": k_wall, "k_ins": k_insulation, "insul": insulation_on,
            "eps": emissivity, "h_forced": h_forced_extra}

    # mass flow from volumetric flow at its reference temperature
    rho_ref = pressure_Pa / (R_SPECIFIC_AIR * T_ref)
    Q = vol_flow_m3h / 3600.0                    # m^3/s
    m_dot = rho_ref * Q                          # kg/s

    # inlet diagnostics
    A = math.pi / 4.0 * D_inner ** 2
    v_in = Q / A
    q0, Ts0, d0 = heat_loss_per_length(T_in, T_amb, m_dot, geom, pressure_Pa,
                                        orientation, cp_override)

    # RK4 march
    dx = pipe_length_X / n_steps
    T = T_in
    xs, Ts = [0.0], [T]
    for i in range(n_steps):
        k1 = dTdx(T,                 T_amb, m_dot, geom, pressure_Pa, orientation, cp_override)
        k2 = dTdx(T + 0.5 * dx * k1, T_amb, m_dot, geom, pressure_Pa, orientation, cp_override)
        k3 = dTdx(T + 0.5 * dx * k2, T_amb, m_dot, geom, pressure_Pa, orientation, cp_override)
        k4 = dTdx(T + dx * k3,       T_amb, m_dot, geom, pressure_Pa, orientation, cp_override)
        T += dx / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        xs.append((i + 1) * dx)
        Ts.append(T)

    # skin temperature at every stored node
    skin_K = []
    for t in Ts:
        _, Tsi, _ = heat_loss_per_length(t, T_amb, m_dot, geom, pressure_Pa,
                                          orientation, cp_override)
        skin_K.append(Tsi)

    # profile table (subsampled to profile_rows, always including the last point)
    stride = max(1, len(xs) // profile_rows)
    idx = list(range(0, len(xs), stride))
    if idx[-1] != len(xs) - 1:
        idx.append(len(xs) - 1)
    table = []
    for i in idx:
        qi, _, _ = heat_loss_per_length(Ts[i], T_amb, m_dot, geom, pressure_Pa,
                                         orientation, cp_override)
        table.append({
            "Distance [m]": xs[i],
            "Gas T [degC]": Ts[i] - 273.15,
            "Skin T [degC]": skin_K[i] - 273.15,
            "Heat loss [W/m]": qi,
        })

    return {
        "config": cfg,
        "D_srf": D_srf,
        "m_dot": m_dot,
        "v_in": v_in,
        "Re_inlet": d0["Re"],
        "h_i_inlet": d0["h_i"],
        "h_conv_inlet": d0["h_conv"],
        "h_rad_inlet": d0["h_rad"],
        "h_o_inlet": d0["h_o"],
        "U_inlet": d0["U_per_len"],
        "q_inlet": q0,
        "Ts_inlet_C": Ts0 - 273.15,
        "T_outlet_C": T - 273.15,
        "T_drop_K": T_inlet_C - (T - 273.15),
        "x_m": xs,
        "gas_C": [t - 273.15 for t in Ts],
        "skin_C": [t - 273.15 for t in skin_K],
        "table": table,
    }


def _print_report(res, cfg):
    print("=" * 62)
    print(" PIPE GAS-COOLING RESULT")
    print("=" * 62)
    print(f" Configuration        : "
          f"{'INSULATED' if cfg['insulation_on'] else 'BARE pipe'}")
    print(f" Inner diameter       : {cfg['D_inner']*1000:8.1f} mm")
    print(f" Outer (radiating) dia: {res['D_srf']*1000:8.1f} mm")
    print(f" Volumetric flow      : {cfg['vol_flow_m3h']:8.0f} m^3/h "
          f"(at {cfg['flow_ref_temp_C']:.0f} degC)")
    print(f" Mass flow            : {res['m_dot']:8.3f} kg/s")
    print(f" Inlet velocity       : {res['v_in']:8.2f} m/s")
    print(f" Reynolds (inlet)     : {res['Re_inlet']:8.0f}")
    print("-" * 62)
    print(" Inlet heat-transfer coefficients:")
    print(f"   h_inside           : {res['h_i_inlet']:8.2f} W/m^2.K")
    print(f"   h_out convection   : {res['h_conv_inlet']:8.2f} W/m^2.K")
    print(f"   h_out radiation    : {res['h_rad_inlet']:8.2f} W/m^2.K")
    print(f"   h_outside total    : {res['h_o_inlet']:8.2f} W/m^2.K")
    print(f"   U per metre        : {res['U_inlet']:8.2f} W/m.K")
    print(f"   heat loss @ inlet  : {res['q_inlet']:8.1f} W/m")
    print(f"   outer skin @ inlet : {res['Ts_inlet_C']:8.1f} degC")
    print("-" * 62)
    print(f" INLET  gas temperature      : {cfg['T_inlet_C']:8.2f} degC")
    print(f" OUTLET gas temp @ X={cfg['pipe_length_X']:6.2f} m : "
          f"{res['T_outlet_C']:8.2f} degC")
    print(f" Temperature drop            : {res['T_drop_K']:8.2f} K")
    print("=" * 62)

    print("\n Distance [m]   Gas T [degC]   Skin T [degC]   loss [W/m]")
    for row in res["table"]:
        print(f" {row['Distance [m]']:9.2f}     {row['Gas T [degC]']:9.2f}     "
              f"{row['Skin T [degC]']:9.2f}     {row['Heat loss [W/m]']:9.1f}")


if __name__ == "__main__":
    result = solve()
    _print_report(result, result["config"])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = result["config"]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(result["x_m"], result["gas_C"], color="#C0392B", lw=2.2, label="Gas temperature")
    ax.plot(result["x_m"], result["skin_C"], color="#2C6FB5", lw=1.8, ls="--",
            label="Outer skin temperature")
    ax.axhline(cfg["T_ambient_C"], color="grey", lw=1, ls=":",
               label=f"Ambient ({cfg['T_ambient_C']:.0f} °C)")
    ax.scatter([result["x_m"][0], result["x_m"][-1]],
               [result["gas_C"][0], result["gas_C"][-1]], color="#C0392B", zorder=5, s=35)
    cfgname = "insulated" if cfg["insulation_on"] else "bare"
    ax.set_title(f"Gas temperature vs distance  (DN{cfg['D_inner']*1000:.0f}, {cfgname}, "
                 f"{cfg['vol_flow_m3h']:.0f} m³/h)")
    ax.set_xlabel("Distance from inlet, x  [m]")
    ax.set_ylabel("Temperature  [°C]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    ax.set_xlim(0, result["x_m"][-1])
    fig.tight_layout()
    fig.savefig("temperature_profile.png", dpi=130)
    print("\n Figure saved to: temperature_profile.png")
