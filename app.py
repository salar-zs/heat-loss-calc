"""
Streamlit front-end for heat_loss_calc.py
===================================================================
Gives stakeholders a browser GUI to enter pipe / gas / ambient
conditions and see the outlet temperature, a temperature-vs-distance
plot, and a distance/temperature/heat-loss table.

Run with:   streamlit run app.py
===================================================================
"""

import pandas as pd
import streamlit as st

from heat_loss_calc import DEFAULT_INPUTS, solve

st.set_page_config(page_title="Pipe Gas-Cooling Calculator", layout="wide")

st.title("Pipe / Duct Gas-Cooling Calculator")
st.caption(
    "Estimates the downstream gas temperature after a length of pipe or duct, "
    "accounting for internal convection, wall & insulation conduction, and "
    "external convection + radiation to ambient."
)

d = DEFAULT_INPUTS

with st.sidebar:
    st.header("Inputs")

    st.subheader("Geometry")
    D_inner = st.number_input("Pipe inner diameter [m]", min_value=0.01,
                               value=d["D_inner"], step=0.01, format="%.3f")
    wall_thickness = st.number_input("Wall thickness [m]", min_value=0.0001,
                                      value=d["wall_thickness"], step=0.001, format="%.4f")
    k_wall = st.number_input("Wall conductivity, steel [W/m.K]", min_value=0.1,
                              value=d["k_wall"], step=1.0)

    insulation_on = st.checkbox("Insulated pipe", value=d["insulation_on"])
    insul_thickness = st.number_input("Insulation thickness [m]", min_value=0.0,
                                       value=d["insul_thickness"], step=0.01, format="%.3f",
                                       disabled=not insulation_on)
    k_insulation = st.number_input("Insulation conductivity [W/m.K]", min_value=0.001,
                                    value=d["k_insulation"], step=0.005, format="%.3f",
                                    disabled=not insulation_on)

    emissivity = st.slider("Outer surface emissivity [-]", min_value=0.05, max_value=1.0,
                            value=d["emissivity"], step=0.05)

    st.subheader("Flow")
    vol_flow_m3h = st.number_input("Volumetric flow rate [m³/h]", min_value=1.0,
                                    value=d["vol_flow_m3h"], step=100.0)
    flow_ref_temp_C = st.number_input("Temperature flow is quoted at [°C]",
                                       value=d["flow_ref_temp_C"], step=10.0)
    pressure_Pa = st.number_input("Static pressure [Pa]", min_value=1.0,
                                   value=d["pressure_Pa"], step=100.0)

    st.subheader("Conditions")
    T_inlet_C = st.number_input("Gas inlet temperature [°C]", value=d["T_inlet_C"], step=10.0)
    T_ambient_C = st.number_input("Ambient temperature [°C]", value=d["T_ambient_C"], step=1.0)
    pipe_length_X = st.number_input("Pipe length to evaluate [m]", min_value=0.1,
                                     value=d["pipe_length_X"], step=1.0)

    st.subheader("Outside heat transfer")
    orientation = st.selectbox("Orientation", ["horizontal"],
                                index=0, help="Natural-convection correlation used")
    h_forced_extra = st.number_input(
        "Extra external convection [W/m².K]", min_value=0.0,
        value=d["h_forced_extra"], step=1.0,
        help="e.g. fan-stirred engine room air ~10-25 W/m².K")

    run_clicked = st.button("Calculate", type="primary", width="stretch")

# Run on first load and whenever the button is pressed
if "result" not in st.session_state or run_clicked:
    st.session_state["result"] = solve(
        D_inner=D_inner,
        wall_thickness=wall_thickness,
        k_wall=k_wall,
        insulation_on=insulation_on,
        insul_thickness=insul_thickness,
        k_insulation=k_insulation,
        emissivity=emissivity,
        vol_flow_m3h=vol_flow_m3h,
        flow_ref_temp_C=flow_ref_temp_C,
        pressure_Pa=pressure_Pa,
        T_inlet_C=T_inlet_C,
        T_ambient_C=T_ambient_C,
        pipe_length_X=pipe_length_X,
        orientation=orientation,
        h_forced_extra=h_forced_extra,
    )

res = st.session_state["result"]
cfg = res["config"]

# ---- headline results ----
c1, c2, c3 = st.columns(3)
c1.metric("Outlet gas temperature", f"{res['T_outlet_C']:.1f} °C")
c2.metric("Temperature drop", f"{res['T_drop_K']:.1f} K")
c3.metric("Heat loss @ inlet", f"{res['q_inlet']:.0f} W/m")

c4, c5, c6 = st.columns(3)
c4.metric("Mass flow", f"{res['m_dot']:.3f} kg/s")
c5.metric("Inlet velocity", f"{res['v_in']:.2f} m/s")
c6.metric("Reynolds number (inlet)", f"{res['Re_inlet']:.0f}")

with st.expander("Inlet heat-transfer coefficients"):
    st.write(
        f"- h inside (forced convection): **{res['h_i_inlet']:.2f} W/m².K**\n"
        f"- h outside, natural convection: **{res['h_conv_inlet']:.2f} W/m².K**\n"
        f"- h outside, radiation: **{res['h_rad_inlet']:.2f} W/m².K**\n"
        f"- h outside, total: **{res['h_o_inlet']:.2f} W/m².K**\n"
        f"- U per metre: **{res['U_inlet']:.2f} W/m.K**\n"
        f"- Outer skin temperature @ inlet: **{res['Ts_inlet_C']:.1f} °C**"
    )

# ---- plot ----
st.subheader("Temperature profile along the pipe")
plot_df = pd.DataFrame({
    "Distance (m)": res["x_m"],
    "Gas temperature (°C)": res["gas_C"],
    "Outer skin temperature (°C)": res["skin_C"],
})
st.line_chart(plot_df, x="Distance (m)",
              y=["Gas temperature (°C)", "Outer skin temperature (°C)"])

# ---- table ----
st.subheader("Distance / temperature / heat-loss table")
table_df = pd.DataFrame(res["table"]).round(2)
st.dataframe(table_df, width="stretch", hide_index=True)

st.download_button(
    "Download table as CSV",
    data=table_df.to_csv(index=False).encode("utf-8"),
    file_name="temperature_profile.csv",
    mime="text/csv",
)

cfgname = "insulated" if cfg["insulation_on"] else "bare"
st.caption(
    f"Configuration: {cfgname} pipe, DN{cfg['D_inner']*1000:.0f}, "
    f"outer (radiating) diameter {res['D_srf']*1000:.1f} mm, "
    f"{cfg['vol_flow_m3h']:.0f} m³/h at {cfg['flow_ref_temp_C']:.0f} °C."
)
