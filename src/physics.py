# -*- coding: utf-8 -*-
"""Two-layer freshwater column + dynamic lake-ice 0D energy balance model.

Uses native SI precipitation flux (kg m-2 s-1), daily runoff converted from
mm w.e. day-1 to kg m-2 s-1, meteorology-only day-0 initialization, and a
1-year cyclic 1980 spin-up preceding the 1980-2024 daily integration.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Physical constants (SI units)
SIGMA = 5.670374419e-8   # Stefan-Boltzmann constant (W m-2 K-4)
R_D = 287.05             # Dry air gas constant (J kg-1 K-1)
CP_AIR = 1004.0          # Specific heat of air (J kg-1 K-1)
RHO_W = 1000.0           # Freshwater density (kg m-3)
CP_W = 4186.0            # Specific heat of liquid water (J kg-1 K-1)
EPS_W = 0.97             # Open-water longwave emissivity
EPS_I = 0.98             # Ice-surface longwave emissivity
LV = 2.5e6               # Latent heat of vaporization (J kg-1)
LS = 2.834e6             # Latent heat of sublimation (J kg-1)
K_ICE = 2.2              # Thermal conductivity of freshwater ice (W m-1 K-1)
ALB_W = 0.08             # Open-water shortwave albedo
ALB_I = 0.60             # Lake-ice shortwave albedo
CH0 = 1.3e-3             # Sensible heat bulk transfer coefficient
CE0 = 1.3e-3             # Latent heat bulk transfer coefficient
T0_K = 273.15            # Freezing point of freshwater (K)

# Two-layer mixed-layer and lake-ice parameters
HMIN_OPEN = 1.5          # Minimum open-water mixed-layer depth (m)
KD_SW = 0.50             # Shortwave attenuation coefficient (m-1)
KZ_STRAT = 1.0e-6        # Stratified thermocline diffusivity (m2 s-1)
KZ_NEUTRAL = 2.0e-5      # Weakly stratified thermocline diffusivity (m2 s-1)
KZ_BETA = 3.0            # Stratification damping factor (K-1)
RHO_I = 917.0            # Freshwater ice density (kg m-3)
LF_ICE = 3.337e5         # Latent heat of fusion of ice (J kg-1)
HI_MAX = 5.0             # Upper cap on ice thickness (m)
TS_ICE_MIN = -50.0       # Lower bound for ice-surface temperature solver (deg C)

PHYS_COLS_ORDER = [
    "Qsw_w", "Qlw_w", "Qsh_w", "Qlh_w", "Qprec_w", "Qadv_w",
    "Qsw_i", "Qlw_i", "Qsh_i", "Qlh_i", "Qcond_i",
    "hmix0_open", "hmix0_ice",
    "TaK", "U10", "Ts_prevK",
]

BASIC_INPUT_COLS = [
    "SW_down", "LW_down", "T2M", "Q2M", "PSURF", "U10",
    "sin_day", "cos_day",
    "Ts_physC", "Ts_botC",
]


def saturation_vapor_pressure_k(tk, over_ice: bool = False):
    """Buck (1981) saturation vapor pressure (Pa) from temperature in K."""
    t_c = tk - T0_K
    if over_ice:
        return 6.1115 * np.exp((23.036 * t_c) / (279.82 + t_c)) * 100.0
    return 6.1121 * np.exp((17.502 * t_c) / (240.97 + t_c)) * 100.0


def air_density(p_pa: np.ndarray, t_k: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Moist air density (kg m-3)."""
    tv = t_k * (1.0 + 0.61 * np.maximum(q, 0.0))
    return p_pa / (R_D * tv)


def mmday_to_kgm2s(mm_day: np.ndarray) -> np.ndarray:
    """Convert water-equivalent flux from mm day-1 (= kg m-2 day-1) to kg m-2 s-1."""
    return mm_day / 86400.0


def _ice_qsat_and_slope(ts_k: float, ps: float) -> tuple[float, float]:
    t_c = ts_k - T0_K
    denom_t = 279.82 + t_c
    if denom_t < 20.0:
        denom_t = 20.0
    es = 6.1115 * np.exp((23.036 * t_c) / denom_t) * 100.0
    des_dt = es * (23.036 * 279.82) / (denom_t * denom_t)
    eps = 0.622
    ps = float(ps) if ps > 1000.0 else 1000.0
    if es > 0.5 * ps:
        es = 0.5 * ps
        des_dt = 0.0
    gap = ps - (1.0 - eps) * es
    qsat = eps * es / gap
    dq_dt = eps * des_dt * ps / (gap * gap)
    if qsat < 0.0:
        return 0.0, 0.0
    if qsat > 0.05:
        return 0.05, 0.0
    return float(qsat), float(dq_dt)


def _ice_surface_balance(
    ts_k: float,
    qsw: float,
    lwd: float,
    gsh: float,
    glh: float,
    ta_k: float,
    ps: float,
    q2m: float,
    k_over_h: float,
) -> tuple[float, float, float, float, float, float]:
    qsat, dq_dt = _ice_qsat_and_slope(ts_k, ps)
    qlw = lwd - EPS_I * SIGMA * (ts_k ** 4)
    qsh = gsh * (ta_k - ts_k)
    qlh = glh * (q2m - qsat)
    qcond = k_over_h * (T0_K - ts_k)
    flux = qsw + qlw + qsh + qlh + qcond
    slope = -4.0 * EPS_I * SIGMA * (ts_k ** 3) - gsh - glh * dq_dt - k_over_h
    return float(flux), float(slope), float(qlw), float(qsh), float(qlh), float(qcond)


def solve_ice_surface_c(
    qsw: float,
    lwd: float,
    gsh: float,
    glh: float,
    ta_k: float,
    ps: float,
    q2m: float,
    hi: float,
) -> tuple[float, float, float, float, float, float]:
    """Quasi-steady daily ice-surface temperature (<= 0 deg C) and melt flux."""
    k_over_h = K_ICE / max(float(hi), 1e-3)
    f0, _, qlw, qsh, qlh, qcond = _ice_surface_balance(
        T0_K, qsw, lwd, gsh, glh, ta_k, ps, q2m, k_over_h
    )
    if f0 >= 0.0:
        return 0.0, f0, qlw, qsh, qlh, qcond

    ts_lo = T0_K + TS_ICE_MIN
    f_lo, _, qlw, qsh, qlh, qcond = _ice_surface_balance(
        ts_lo, qsw, lwd, gsh, glh, ta_k, ps, q2m, k_over_h
    )
    if f_lo <= 0.0:
        return TS_ICE_MIN, f_lo, qlw, qsh, qlh, qcond

    ts_k = ta_k if ta_k < T0_K else (T0_K - 1.0)
    if ts_k < ts_lo:
        ts_k = ts_lo
    qlw = qsh = qlh = qcond = 0.0
    for _ in range(12):
        flux, slope, qlw, qsh, qlh, qcond = _ice_surface_balance(
            ts_k, qsw, lwd, gsh, glh, ta_k, ps, q2m, k_over_h
        )
        if slope > -1e-6:
            slope = -1e-6
        ts_new = ts_k - flux / slope
        if ts_new < ts_lo:
            ts_new = ts_lo
        elif ts_new > T0_K:
            ts_new = T0_K
        if abs(ts_new - ts_k) < 1e-3:
            ts_k = ts_new
            break
        ts_k = ts_new

    flux, _, qlw, qsh, qlh, qcond = _ice_surface_balance(
        ts_k, qsw, lwd, gsh, glh, ta_k, ps, q2m, k_over_h
    )
    if abs(flux) > 5.0:
        lo, hi_b = ts_lo, T0_K
        for _ in range(40):
            mid = 0.5 * (lo + hi_b)
            flux, _, qlw, qsh, qlh, qcond = _ice_surface_balance(
                mid, qsw, lwd, gsh, glh, ta_k, ps, q2m, k_over_h
            )
            if flux > 0.0:
                lo = mid
            else:
                hi_b = mid
        ts_k = 0.5 * (lo + hi_b)
        flux, _, qlw, qsh, qlh, qcond = _ice_surface_balance(
            ts_k, qsw, lwd, gsh, glh, ta_k, ps, q2m, k_over_h
        )
    return float(ts_k - T0_K), float(flux), qlw, qsh, qlh, qcond


def integrate_lake_column(
    ta_k: np.ndarray,
    ps: np.ndarray,
    q2m: np.ndarray,
    u10: np.ndarray,
    sw: np.ndarray,
    lwd: np.ndarray,
    frain_kgm2s: np.ndarray,
    frun_kgm2s: np.ndarray,
    depth_m: float,
) -> dict[str, np.ndarray]:
    """Integrate the 0D two-layer + lake-ice energy balance forward in daily steps.

    Inputs must already be in SI units:
      ta_k (K), ps (Pa), q2m (kg kg-1), u10 (m s-1), sw/lwd (W m-2),
      frain_kgm2s (kg m-2 s-1), frun_kgm2s (kg m-2 s-1).
    Initialization uses day-0 air temperature only (no satellite observation leakage).
    """
    n = len(ta_k)
    ta_c = ta_k - T0_K
    rho_a = air_density(ps, ta_k, q2m)

    ts_init_c = float(min(ta_c[0], 0.0)) if ta_c[0] <= 0.0 else float(ta_c[0])
    dt = 86400.0
    eps = 0.622
    depth_cap = float(depth_m) if np.isfinite(depth_m) and depth_m > 0.0 else 5.0
    h_max = depth_cap if depth_cap >= 0.3 else 0.3

    hi = 0.5 if ts_init_c <= 0.0 else 0.0
    tm = 0.0 if hi > 0.0 else max(ts_init_c, 0.0)
    tb = 3.0 if hi > 0.0 else min(tm, 4.0)
    h_state = min(HMIN_OPEN, h_max)

    ts_prev_c = np.zeros(n, dtype=np.float64)
    ts_phys_c = np.zeros(n, dtype=np.float64)
    ts_bot_c = np.zeros(n, dtype=np.float64)

    qsw_w = np.zeros(n, dtype=np.float64)
    qlw_w = np.zeros(n, dtype=np.float64)
    qsh_w = np.zeros(n, dtype=np.float64)
    qlh_w = np.zeros(n, dtype=np.float64)
    qprec_w = np.zeros(n, dtype=np.float64)
    qadv_w = np.zeros(n, dtype=np.float64)

    qsw_i = np.zeros(n, dtype=np.float64)
    qlw_i = np.zeros(n, dtype=np.float64)
    qsh_i = np.zeros(n, dtype=np.float64)
    qlh_i = np.zeros(n, dtype=np.float64)
    qcond_i = np.zeros(n, dtype=np.float64)

    hmix_open = np.zeros(n, dtype=np.float64)
    hmix_ice = np.zeros(n, dtype=np.float64)

    def _remap(tm_now: float, tb_now: float, h_old: float, h_new: float):
        h_old = float(min(max(h_old, 0.05), h_max))
        h_new = float(min(max(h_new, min(HMIN_OPEN, h_max)), h_max))
        if h_new >= h_max - 0.05:
            tm_now = (tm_now * h_old + tb_now * max(h_max - h_old, 0.0)) / h_max
            return tm_now, tm_now, h_max
        if h_new > h_old:
            dh = h_new - h_old
            tm_now = (tm_now * h_old + tb_now * dh) / h_new
        elif h_new < h_old:
            h_bot = max(h_max - h_old, 0.0)
            tb_now = (tb_now * h_bot + tm_now * (h_old - h_new)) / max(h_max - h_new, 0.05)
        return tm_now, tb_now, h_new

    def _water_heat(tm_now: float, tb_now: float, h: float, q_other: float, qsw_total: float):
        h = float(min(max(h, 0.05), h_max))
        if h >= h_max - 0.05:
            tm_now = tm_now + dt * (q_other + qsw_total) / (RHO_W * CP_W * h_max)
            return tm_now, tm_now
        transmit = float(np.exp(-KD_SW * h))
        qsw_bot = qsw_total * transmit
        q_mix = q_other + (qsw_total - qsw_bot)
        strat = max(tm_now - tb_now, 0.0)
        kz = KZ_STRAT + (KZ_NEUTRAL - KZ_STRAT) / (1.0 + KZ_BETA * strat)
        gap = max(0.5 * h + 0.5 * (h_max - h), 1.0)
        cm = RHO_W * CP_W * h
        cb = RHO_W * CP_W * max(h_max - h, 0.05)
        g = RHO_W * CP_W * kz / gap * dt
        rhs_m = cm * tm_now + q_mix * dt
        rhs_b = cb * tb_now + qsw_bot * dt
        det = (cm + g) * (cb + g) - g * g
        tm_now = ((cb + g) * rhs_m + g * rhs_b) / det
        tb_now = (g * rhs_m + (cm + g) * rhs_b) / det
        return tm_now, tb_now

    def _under_ice(tb_now: float, h: float):
        h = float(min(max(h, 0.05), h_max))
        if h >= h_max - 0.05:
            return 0.0, 0.0
        cb = RHO_W * CP_W * max(h_max - h, 0.05)
        gap = max(0.5 * h_max, 1.0)
        g = RHO_W * CP_W * KZ_STRAT / gap * dt
        tb_now = cb * tb_now / (cb + g)
        return 0.0, tb_now

    def _convect(tm_now: float, tb_now: float, h: float):
        h = float(h)
        room = 3.0
        while room > 0.05 and h < h_max - 0.05 and (abs(tm_now - 4.0) + 0.05 < abs(tb_now - 4.0)):
            step = min(1.0, room, h_max - h)
            tm_now, tb_now, h = _remap(tm_now, tb_now, h, h + step)
            room -= step
        return tm_now, tb_now, h

    for t in range(n):
        ts_prev_c[t] = ts_init_c if t == 0 else ts_phys_c[t - 1]
        ta_kt = float(ta_k[t])
        ps_t = float(ps[t])
        q_t = float(q2m[t])
        u_t = float(u10[t])
        sw_t = float(sw[t])
        lwd_t = float(lwd[t])
        rho_t = float(rho_a[t])
        frain_t = float(frain_kgm2s[t])
        frun_t = float(frun_kgm2s[t])

        def _fluxes_at(ts_k: float, alb_sw: float, alb_lw_eps: float, latent: float):
            es = saturation_vapor_pressure_k(ts_k, over_ice=(alb_sw == ALB_I))
            gap = ps_t - (1.0 - eps) * es
            if gap < 100.0:
                gap = 100.0
            qsat = float(min(max((eps * es) / gap, 0.0), 0.05))
            qsw_v = (1.0 - alb_sw) * sw_t
            qlw_v = lwd_t - alb_lw_eps * SIGMA * (ts_k ** 4)
            qsh_v = rho_t * CP_AIR * CH0 * u_t * (ta_kt - ts_k)
            qlh_v = rho_t * latent * CE0 * u_t * (q_t - qsat)
            return qsw_v, qlw_v, qsh_v, qlh_v

        def _store_both(ts_k: float, hi_now: float) -> float:
            qsw_v, qlw_v, qsh_v, qlh_v = _fluxes_at(ts_k, ALB_W, EPS_W, LV)
            qsw_w[t], qlw_w[t], qsh_w[t], qlh_w[t] = qsw_v, qlw_v, qsh_v, qlh_v
            qprec_w[t] = frain_t * CP_W * (ta_kt - ts_k)
            tin_k = 0.25 * max(0.0, ta_kt - T0_K) + T0_K
            qadv_w[t] = CP_W * frun_t * (tin_k - ts_k)
            qswi, qlwi, qshi, qlhi = _fluxes_at(ts_k, ALB_I, EPS_I, LS)
            qsw_i[t], qlw_i[t], qsh_i[t], qlh_i[t] = qswi, qlwi, qshi, qlhi
            qcond_i[t] = K_ICE * (T0_K - ts_k) / hi_now if hi_now > 1e-8 else 0.0
            return qsw_v + qlw_v + qsh_v + qlh_v + qprec_w[t] + qadv_w[t]

        h_wind = 2.0 + 10.0 * (1.0 - np.exp(-u_t / 6.0))
        h_target = float(min(max(h_wind, min(HMIN_OPEN, h_max)), h_max))
        if hi <= 1e-8:
            tm, tb, h_state = _remap(tm, tb, h_state, h_target)

        if (hi <= 1e-8) and (tm > 0.0):
            qnet = _store_both(tm + T0_K, hi)
            tm, tb = _water_heat(tm, tb, h_state, qnet - qsw_w[t], qsw_w[t])
            tm, tb, h_state = _convect(tm, tb, h_state)
            if tm >= 0.0:
                tm = float(min(tm, 30.0))
                tb = float(min(max(tb, 0.0), 30.0))
                ts_phys_c[t] = tm
                hi = 0.0
            else:
                hi = RHO_W * CP_W * h_state * (0.0 - tm) / (RHO_I * LF_ICE)
                hi = float(min(max(hi, 0.0), HI_MAX))
                tm = 0.0
                ts_phys_c[t] = 0.0
        else:
            if hi <= 1e-8:
                hi = 0.05
            qsw_ice = (1.0 - ALB_I) * sw_t
            gsh = rho_t * CP_AIR * CH0 * u_t
            glh = rho_t * LS * CE0 * u_t
            ts_ice, melt_flux, qlw_v, qsh_v, qlh_v, qcond_v = solve_ice_surface_c(
                qsw_ice, lwd_t, gsh, glh, ta_kt, ps_t, q_t, hi
            )
            _store_both(ts_ice + T0_K, hi)
            qlw_i[t], qsh_i[t], qlh_i[t], qcond_i[t] = qlw_v, qsh_v, qlh_v, qcond_v
            qsw_i[t] = qsw_ice
            if ts_ice >= 0.0 and melt_flux > 0.0:
                e_need = hi * RHO_I * LF_ICE
                e_in = melt_flux * dt
                if e_in < e_need:
                    hi = float(hi - e_in / (RHO_I * LF_ICE))
                    tm = 0.0
                    ts_phys_c[t] = 0.0
                else:
                    frac_left = 1.0 - e_need / e_in
                    hi = 0.0
                    qnet_w = _store_both(T0_K, hi)
                    tm, tb = _water_heat(
                        0.0, tb, h_state,
                        frac_left * (qnet_w - qsw_w[t]),
                        frac_left * qsw_w[t],
                    )
                    tm, tb, h_state = _convect(tm, tb, h_state)
                    if tm >= 0.0:
                        tm = float(min(tm, 30.0))
                        tb = float(min(max(tb, 0.0), 30.0))
                        ts_phys_c[t] = tm
                    else:
                        hi = RHO_W * CP_W * h_state * (0.0 - tm) / (RHO_I * LF_ICE)
                        hi = float(min(max(hi, 0.0), HI_MAX))
                        tm = 0.0
                        ts_phys_c[t] = 0.0
            else:
                grown = hi * hi + (
                    2.0 * K_ICE * max(-ts_ice, 0.0) * dt / (RHO_I * LF_ICE)
                )
                hi = float(min(np.sqrt(max(grown, 0.0)), HI_MAX))
                tm, tb = _under_ice(tb, h_state)
                ts_phys_c[t] = float(ts_ice)

        ts_bot_c[t] = tb
        hmix_open[t] = h_state
        hmix_ice[t] = hi

    return {
        "Qsw_w": qsw_w, "Qlw_w": qlw_w, "Qsh_w": qsh_w, "Qlh_w": qlh_w,
        "Qprec_w": qprec_w, "Qadv_w": qadv_w,
        "Qsw_i": qsw_i, "Qlw_i": qlw_i, "Qsh_i": qsh_i, "Qlh_i": qlh_i, "Qcond_i": qcond_i,
        "hmix0_open": hmix_open, "hmix0_ice": hmix_ice,
        "TaK": ta_k, "U10": u10, "Ts_prevK": ts_prev_c + T0_K,
        "Ts_physC": ts_phys_c, "Ts_botC": ts_bot_c,
    }


def compute_phys_with_spinup(
    raw_df: pd.DataFrame,
    depth_m: float,
    spinup_days: int = 366,
    keep_context_days: int = 59,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 1-year cyclic spin-up using first-year forcing, then formal integration.

    Returns
    -------
    df_formal : DataFrame
        Formal 1980-01-01..2024-12-31 physical outputs + forcing columns.
    df_with_context : DataFrame
        Last `keep_context_days` of spin-up prepended to `df_formal` (OBS_C=NaN
        in spin-up context) strictly for left-padded daily inference of Jan-Feb 1980.
    """
    df = raw_df.copy()
    df = df.loc[:, ~df.columns.duplicated(keep="first")]

    ta_k = df["T2M"].astype(float).clip(180.0, 340.0).to_numpy()
    ps = df["PSURF"].astype(float).clip(2e4, 1.5e5).to_numpy()
    q2m = df["Q2M"].astype(float).clip(0.0, 0.05).to_numpy()
    u10 = df["U10"].astype(float).clip(lower=0.1).to_numpy()
    sw = df["SW_down"].astype(float).clip(lower=0.0).to_numpy()
    lwd = df["LW_down"].astype(float).clip(lower=0.0).to_numpy()
    # RACMO2.3p2 precip is natively kg m-2 s-1; runoff is mm w.e. day-1 -> kg m-2 s-1
    frain = df["PREC"].astype(float).clip(lower=0.0).to_numpy()
    frun = mmday_to_kgm2s(df["RUNOFF"].astype(float).clip(lower=0.0).to_numpy())

    spin_n = min(int(spinup_days), len(df))
    ta_k_ext = np.concatenate([ta_k[:spin_n], ta_k])
    ps_ext = np.concatenate([ps[:spin_n], ps])
    q2m_ext = np.concatenate([q2m[:spin_n], q2m])
    u10_ext = np.concatenate([u10[:spin_n], u10])
    sw_ext = np.concatenate([sw[:spin_n], sw])
    lwd_ext = np.concatenate([lwd[:spin_n], lwd])
    frain_ext = np.concatenate([frain[:spin_n], frain])
    frun_ext = np.concatenate([frun[:spin_n], frun])

    phys_ext = integrate_lake_column(
        ta_k_ext, ps_ext, q2m_ext, u10_ext, sw_ext, lwd_ext, frain_ext, frun_ext,
        depth_m=depth_m,
    )

    # Build spin-up context index ending 1 day before df.index[0]
    ctx_n = min(int(keep_context_days), spin_n)
    ctx_dates = pd.date_range(
        end=df.index[0] - pd.Timedelta(days=1), periods=ctx_n, freq="D"
    )
    full_index = ctx_dates.append(df.index)

    ctx_raw = df.iloc[spin_n - ctx_n : spin_n].copy()
    ctx_raw.index = ctx_dates
    if "OBS_C" in ctx_raw.columns:
        ctx_raw["OBS_C"] = np.nan
    raw_ext = pd.concat([ctx_raw, df], axis=0)

    slice_start = spin_n - ctx_n
    add_dict = {k: v[slice_start:] for k, v in phys_ext.items()}
    add_df = pd.DataFrame(add_dict, index=full_index)
    add_df["sin_day"] = np.sin(2.0 * np.pi * add_df.index.dayofyear / 365.0)
    add_df["cos_day"] = np.cos(2.0 * np.pi * add_df.index.dayofyear / 365.0)

    df_with_context = pd.concat([raw_ext, add_df], axis=1)
    df_with_context = df_with_context.loc[:, ~df_with_context.columns.duplicated(keep="first")]
    df_formal = df_with_context.iloc[ctx_n:].copy()
    return df_formal, df_with_context
