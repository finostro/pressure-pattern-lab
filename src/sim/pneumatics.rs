use std::f64::consts::PI;

/// Standard atmospheric pressure (Pa)
pub const P_ATM_PA: f64 = 101_325.0;
/// Minimum allowed gauge pressure (Pa, -95 kPa vacuum -> ~6.3 kPa absolute floor)
pub const MIN_GAUGE_PA: f64 = -95_000.0;
/// Specific gas constant for dry air (J / (kg·K))
pub const R_AIR: f64 = 287.05;
/// Ambient air temperature (K, 20 °C)
pub const T_AIR_K: f64 = 293.15;
/// Ideal gas R*T product (J / kg)
pub const RT_AIR: f64 = R_AIR * T_AIR_K;
/// Specific heat ratio for diatomic air
pub const GAMMA_AIR: f64 = 1.4;
/// Specific heat at constant volume for dry air: c_v = R / (gamma - 1) = 717.625 J/(kg·K)
pub const CV_AIR: f64 = R_AIR / (GAMMA_AIR - 1.0);
/// Overall fabric wall heat-transfer coefficient (convection + radiation, W / (m²·K))
/// giving physical V/A-scaled thermal time constant `tau = (m * c_v) / (H_WALL * A)`.
pub const H_WALL_W_M2_K: f64 = 25.0;
/// Dynamic viscosity of air at 20 °C (Pa·s)
pub const MU_AIR: f64 = 1.81e-5;
/// Standard sharp-edged solenoid poppet/orifice discharge coefficient
pub const ORIFICE_CD: f64 = 0.65;
/// Minor fitting loss coefficient (barbed inlet + outlet fittings)
pub const HOSE_MINOR_K: f64 = 1.5;

/// Ephemeral solenoid valve activation state for a single chamber (push-button controlled).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ValveAction {
    #[default]
    Closed,
    Inflate,
    Vent,
}

/// Live supply reservoir tank + compressor state (infinite constant-pressure supply when `volume_m3 <= 0`).
#[derive(Debug, Clone, Copy)]
pub struct ReservoirState {
    pub volume_m3: f64,
    pub air_mass_kg: f64,
    pub setpoint_pa: f64,
    pub compressor_fad_m3_s: f64,
    pub pressure_pa: f64,
}

impl ReservoirState {
    pub fn from_settings(
        setpoint_pa: f64,
        volume_l: Option<f64>,
        compressor_lpm: Option<f64>,
    ) -> Self {
        let sp = setpoint_pa.clamp(MIN_GAUGE_PA, 2_000_000.0);
        let vol_m3 = volume_l.unwrap_or(0.0).max(0.0) * 1e-3;
        let fad_m3_s = compressor_lpm.unwrap_or(0.0).max(0.0) / 60_000.0;
        let air_mass_kg = if vol_m3 > 1e-9 {
            air_mass_from_pv(sp, vol_m3)
        } else {
            0.0
        };
        Self {
            volume_m3: vol_m3,
            air_mass_kg,
            setpoint_pa: sp,
            compressor_fad_m3_s: fad_m3_s,
            pressure_pa: sp,
        }
    }

    pub fn sync_settings(
        &mut self,
        setpoint_pa: f64,
        volume_l: Option<f64>,
        compressor_lpm: Option<f64>,
    ) {
        let sp = setpoint_pa.clamp(MIN_GAUGE_PA, 2_000_000.0);
        let vol_m3 = volume_l.unwrap_or(0.0).max(0.0) * 1e-3;
        let fad_m3_s = compressor_lpm.unwrap_or(0.0).max(0.0) / 60_000.0;
        let vol_changed = (vol_m3 - self.volume_m3).abs() > 1e-9;
        let sp_changed = (sp - self.setpoint_pa).abs() > 1.0;
        self.volume_m3 = vol_m3;
        self.setpoint_pa = sp;
        self.compressor_fad_m3_s = fad_m3_s;
        if vol_m3 <= 1e-9 {
            self.air_mass_kg = 0.0;
            self.pressure_pa = sp;
        } else if vol_changed || sp_changed || self.air_mass_kg <= 1e-12 {
            self.air_mass_kg = air_mass_from_pv(sp, vol_m3);
            self.pressure_pa = sp;
        }
    }

    /// Update finite tank mass & pressure given `dm_drawn_kg` drawn by chambers over `dt_s`.
    /// Returns live reservoir gauge pressure (Pa).
    pub fn step(&mut self, dm_drawn_kg: f64, dt_s: f64) -> f64 {
        if self.volume_m3 <= 1e-9 {
            self.pressure_pa = self.setpoint_pa;
            return self.pressure_pa;
        }
        let m_min = (P_ATM_PA * 0.05) * self.volume_m3 / RT_AIR;
        self.air_mass_kg = (self.air_mass_kg - dm_drawn_kg).max(m_min);
        let p_cur = gauge_pressure_from_mv(self.air_mass_kg, self.volume_m3);
        if self.compressor_fad_m3_s > 1e-9 && dt_s > 0.0 {
            if self.setpoint_pa > 0.0 && p_cur < self.setpoint_pa {
                let load = (p_cur.max(0.0) / self.setpoint_pa.max(10_000.0)).clamp(0.0, 1.0);
                let q_fad = self.compressor_fad_m3_s * (1.0 - 0.5 * load);
                let rho_atm = P_ATM_PA / RT_AIR;
                let m_set = air_mass_from_pv(self.setpoint_pa, self.volume_m3);
                self.air_mass_kg = (self.air_mass_kg + rho_atm * q_fad * dt_s).min(m_set);
            } else if self.setpoint_pa < 0.0 && p_cur > self.setpoint_pa {
                let p_abs = (p_cur + P_ATM_PA).max(P_ATM_PA * 0.05);
                let rho_cur = p_abs / RT_AIR;
                let m_set = air_mass_from_pv(self.setpoint_pa, self.volume_m3);
                self.air_mass_kg = (self.air_mass_kg - rho_cur * self.compressor_fad_m3_s * dt_s)
                    .max(m_set)
                    .max(m_min);
            }
        }
        self.pressure_pa = gauge_pressure_from_mv(self.air_mass_kg, self.volume_m3);
        self.pressure_pa
    }
}

/// Live per-chamber gas & solenoid-valve state used identically by CPU and GPU solvers.
#[derive(Debug, Clone, Copy)]
pub struct ChamberGasState {
    pub sealed: bool,
    pub air_mass_kg: f64,
    /// Internal gas temperature (K); evolves adiabatically under rapid compression/expansion
    /// and relaxes back toward ambient `T_AIR_K` across the fabric wall.
    pub temp_k: f64,
    /// Previous chamber volume (m³) for polytropic compression work `T *= (V_prev / V)^(gamma - 1)`.
    pub last_volume_m3: f64,
    pub orifice_diam_m: f64,
    pub hose_diam_m: f64,
    pub hose_len_m: f64,
    /// Equivalent chamber + seam leakage orifice diameter (m); 0.0 = airtight.
    pub leak_diam_m: f64,
    /// Chamber exterior/interior fabric wall area (m²) for physical V/A thermal relaxation `tau`.
    /// When `<= 0.0`, estimated from spherical equivalent `4.836 * V^(2/3)`.
    pub surface_area_m2: f64,
    /// Signed solenoid/regulator spool position in `[-1, +1]` (`+1` = full inflate, `-1` = full vent).
    pub spool_pos: f64,
    /// First-order valve spool actuation time constant (s); `0.0` = instant.
    pub valve_tau_s: f64,
    /// When true on a non-sealed chamber, a proportional regulator drives flow through the valve & hose.
    pub regulated_flow_limited: bool,
    /// Regulator target gauge pressure (Pa) when `regulated_flow_limited` is active.
    pub reg_setpoint_pa: f64,
    /// Mass (kg) drawn from the supply reservoir during the most recent `step_chamber_gas_substeps` call.
    pub last_res_draw_kg: f64,
    pub valve: ValveAction,
    pub last_flow_kg_s: f64,
    pub mass_initialized: bool,
}

impl ChamberGasState {
    pub fn from_chamber(sealed: bool, orifice_mm: f64, hose_id_mm: f64, hose_len_m: f64) -> Self {
        Self {
            sealed,
            air_mass_kg: 0.0,
            temp_k: T_AIR_K,
            last_volume_m3: 0.0,
            orifice_diam_m: (orifice_mm * 1e-3).clamp(1e-4, 0.05),
            hose_diam_m: (hose_id_mm * 1e-3).clamp(2e-4, 0.10),
            hose_len_m: hose_len_m.clamp(0.01, 50.0),
            leak_diam_m: 0.0,
            surface_area_m2: 0.0,
            spool_pos: 0.0,
            valve_tau_s: 0.0,
            regulated_flow_limited: false,
            reg_setpoint_pa: 0.0,
            last_res_draw_kg: 0.0,
            valve: ValveAction::Closed,
            last_flow_kg_s: 0.0,
            mass_initialized: false,
        }
    }
}

/// Compute air mass (kg) inside a chamber of volume `volume_m3` at `gauge_pa` (supports vacuum down
/// to `MIN_GAUGE_PA = -95 kPa`) via Ideal Gas Law: `m = (P_gauge + P_atm) * V / (R_air * T)`.
pub fn air_mass_from_pv(gauge_pa: f64, volume_m3: f64) -> f64 {
    let p_abs = (gauge_pa.max(MIN_GAUGE_PA) + P_ATM_PA).max(P_ATM_PA * 0.05);
    let v = volume_m3.max(1e-7);
    p_abs * v / RT_AIR
}

/// Compute gauge pressure (Pa, signed: negative under vacuum down to `MIN_GAUGE_PA`) from trapped
/// air mass (kg), volume (m³), and temperature (K): `P_gauge = max(m * R_air * T / V - P_atm, MIN_GAUGE_PA)`.
pub fn gauge_pressure_from_mvt(air_mass_kg: f64, volume_m3: f64, temp_k: f64) -> f64 {
    if volume_m3 <= 1e-7 || air_mass_kg <= 0.0 {
        return 0.0;
    }
    let t_eff = temp_k.clamp(T_AIR_K * 0.55, T_AIR_K * 2.0);
    let p_abs = air_mass_kg * R_AIR * t_eff / volume_m3;
    (p_abs - P_ATM_PA).max(MIN_GAUGE_PA)
}

/// Compute isothermal gauge pressure (Pa) at ambient temperature `T_AIR_K`.
pub fn gauge_pressure_from_mv(air_mass_kg: f64, volume_m3: f64) -> f64 {
    gauge_pressure_from_mvt(air_mass_kg, volume_m3, T_AIR_K)
}

/// Exact ISO 6358 / Saint-Venant–Wantzel compressible orifice mass flow rate (kg/s) at upstream
/// stagnation temperature `t_up_k` (K), including sonic choking at `P_down / P_up <= 0.5283`.
pub fn orifice_mass_flow_at_temp_kg_s(
    p_up_abs: f64,
    p_down_abs: f64,
    orifice_diam_m: f64,
    t_up_k: f64,
) -> f64 {
    if p_up_abs <= p_down_abs || p_up_abs <= 1.0 || orifice_diam_m <= 1e-6 {
        return 0.0;
    }
    let rt = R_AIR * t_up_k.clamp(100.0, 2000.0);
    let area = 0.25 * PI * orifice_diam_m * orifice_diam_m;
    let r = (p_down_abs / p_up_abs).clamp(0.0, 1.0);
    let r_crit = (2.0 / (GAMMA_AIR + 1.0)).powf(GAMMA_AIR / (GAMMA_AIR - 1.0));
    if r <= r_crit {
        let choked_term = (GAMMA_AIR / rt)
            * (2.0 / (GAMMA_AIR + 1.0)).powf((GAMMA_AIR + 1.0) / (GAMMA_AIR - 1.0));
        ORIFICE_CD * area * p_up_abs * choked_term.sqrt()
    } else {
        let sub_term = (2.0 * GAMMA_AIR / (rt * (GAMMA_AIR - 1.0)))
            * (r.powf(2.0 / GAMMA_AIR) - r.powf((GAMMA_AIR + 1.0) / GAMMA_AIR)).max(0.0);
        ORIFICE_CD * area * p_up_abs * sub_term.sqrt()
    }
}

/// Exact ISO 6358 compressible orifice mass flow rate (kg/s) at ambient upstream temperature `T_AIR_K`.
pub fn orifice_mass_flow_kg_s(p_up_abs: f64, p_down_abs: f64, orifice_diam_m: f64) -> f64 {
    orifice_mass_flow_at_temp_kg_s(p_up_abs, p_down_abs, orifice_diam_m, T_AIR_K)
}

/// Darcy–Weisbach friction pressure drop (Pa) for compressible air flowing at `mdot` (kg/s)
/// through a smooth circular hose at mean absolute pressure `p_mean_abs` and temperature `t_k`.
pub fn hose_pressure_drop_at_temp_pa(
    mdot: f64,
    p_mean_abs: f64,
    hose_diam_m: f64,
    hose_len_m: f64,
    t_k: f64,
) -> f64 {
    if mdot <= 1e-12 || hose_diam_m <= 1e-6 || p_mean_abs <= 1.0 {
        return 0.0;
    }
    let rt = R_AIR * t_k.clamp(100.0, 2000.0);
    let area = 0.25 * PI * hose_diam_m * hose_diam_m;
    let rho = (p_mean_abs / rt).max(0.02);
    let re = (4.0 * mdot) / (PI * hose_diam_m * MU_AIR);
    let f_darcy = if re <= 2300.0 {
        64.0 / re.max(1.0)
    } else if re >= 4000.0 {
        0.3164 * re.powf(-0.25)
    } else {
        let t = (re - 2300.0) / (4000.0 - 2300.0);
        let f_lam = 64.0 / 2300.0;
        let f_turb = 0.3164 * 4000.0_f64.powf(-0.25);
        f_lam + t * (f_turb - f_lam)
    };
    let k_tot = f_darcy * (hose_len_m.max(0.0) / hose_diam_m) + HOSE_MINOR_K;
    k_tot * (mdot * mdot) / (2.0 * rho * area * area)
}

/// Darcy–Weisbach friction pressure drop (Pa) at ambient temperature `T_AIR_K`.
pub fn hose_pressure_drop_pa(mdot: f64, p_mean_abs: f64, hose_diam_m: f64, hose_len_m: f64) -> f64 {
    hose_pressure_drop_at_temp_pa(mdot, p_mean_abs, hose_diam_m, hose_len_m, T_AIR_K)
}

/// Coupled series **Valve → Hose** mass flow rate (kg/s) at upstream temperature `t_up_k`
/// (used when inflating: `supply -> valve orifice -> P_mid -> hose -> chamber`).
pub fn coupled_valve_hose_flow_at_temp_kg_s(
    p_up_abs: f64,
    p_down_abs: f64,
    orifice_diam_m: f64,
    hose_diam_m: f64,
    hose_len_m: f64,
    t_up_k: f64,
) -> f64 {
    if p_up_abs <= p_down_abs + 1e-3 || orifice_diam_m <= 1e-6 || hose_diam_m <= 1e-6 {
        return 0.0;
    }
    let mut lo = p_down_abs;
    let mut hi = p_up_abs;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let mdot = orifice_mass_flow_at_temp_kg_s(p_up_abs, mid, orifice_diam_m, t_up_k);
        let p_hose_mean = 0.5 * (mid + p_down_abs);
        let dp_hose =
            hose_pressure_drop_at_temp_pa(mdot, p_hose_mean, hose_diam_m, hose_len_m, t_up_k);
        let residual = (mid - p_down_abs) - dp_hose;
        if residual < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p_mid = 0.5 * (lo + hi);
    orifice_mass_flow_at_temp_kg_s(p_up_abs, p_mid, orifice_diam_m, t_up_k)
}

/// Coupled series **Valve → Hose** mass flow rate (kg/s) at ambient temperature `T_AIR_K`.
pub fn coupled_valve_hose_flow_kg_s(
    p_up_abs: f64,
    p_down_abs: f64,
    orifice_diam_m: f64,
    hose_diam_m: f64,
    hose_len_m: f64,
) -> f64 {
    coupled_valve_hose_flow_at_temp_kg_s(
        p_up_abs,
        p_down_abs,
        orifice_diam_m,
        hose_diam_m,
        hose_len_m,
        T_AIR_K,
    )
}

/// Coupled series **Hose → Valve** mass flow rate (kg/s) at upstream temperature `t_up_k`
/// (used when venting: `chamber -> hose -> P_mid -> valve orifice -> exhaust`, where hose friction
/// reduces the valve inlet pressure `P_mid` before the orifice).
pub fn coupled_hose_valve_vent_flow_kg_s(
    p_up_abs: f64,
    p_down_abs: f64,
    orifice_diam_m: f64,
    hose_diam_m: f64,
    hose_len_m: f64,
    t_up_k: f64,
) -> f64 {
    if p_up_abs <= p_down_abs + 1e-3 || orifice_diam_m <= 1e-6 || hose_diam_m <= 1e-6 {
        return 0.0;
    }
    let mut lo = p_down_abs;
    let mut hi = p_up_abs;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let mdot = orifice_mass_flow_at_temp_kg_s(mid, p_down_abs, orifice_diam_m, t_up_k);
        let p_hose_mean = 0.5 * (p_up_abs + mid);
        let dp_hose =
            hose_pressure_drop_at_temp_pa(mdot, p_hose_mean, hose_diam_m, hose_len_m, t_up_k);
        // f(mid) = (P_up - mid) - dP_hose(mdot(mid)) strictly decreases with mid
        let residual = (p_up_abs - mid) - dp_hose;
        if residual > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p_mid = 0.5 * (lo + hi);
    orifice_mass_flow_at_temp_kg_s(p_mid, p_down_abs, orifice_diam_m, t_up_k)
}

/// Advance a single chamber's gas mass, polytropic temperature, and gauge pressure over `dt_s`
/// using `n_sub` internal substeps (use `n_sub = 8` for frame-level calls, `n_sub = 1` when already
/// stepping per XPBD physics substep at ~1 kHz).
///
/// Captures:
/// - Adiabatic compression/expansion work `T *= (V_prev / V)^(gamma - 1)` (`gamma = 1.4`)
/// - Open-system first-law fill enthalpy (`h_in = c_p * T_res`, `dT = (gamma*T_res - T)*dm/m`)
///   and isentropic venting (`dT/T = (gamma - 1)*dm/m`)
/// - Compressible ISO 6358 orifice + Darcy-Weisbach hose flow at live upstream temperature
///   (valve → hose on fill, hose → valve on vent) + vacuum support down to `MIN_GAUGE_PA`
/// - Physical chamber wall thermal relaxation `tau = (m * c_v) / (H_WALL * A_surface)`
///
/// Returns `(new_gauge_pa, average_flow_kg_s)`.
pub fn step_chamber_gas_substeps(
    state: &mut ChamberGasState,
    volume_m3: f64,
    reservoir_gauge_pa: f64,
    dt_s: f64,
    n_sub: usize,
) -> (f64, f64) {
    let vol = volume_m3.max(1e-6);
    let n_sub = n_sub.max(1);
    let p_res_abs = (P_ATM_PA + reservoir_gauge_pa.max(MIN_GAUGE_PA)).max(P_ATM_PA * 0.05);
    let h = dt_s / (n_sub as f64);
    let m0 = state.air_mass_kg;
    let v_start = if state.last_volume_m3 > 1e-6 {
        state.last_volume_m3
    } else {
        vol
    };
    if !state.temp_k.is_finite() || state.temp_k <= 10.0 {
        state.temp_k = T_AIR_K;
    }
    let mut res_draw_accum = 0.0_f64;

    for k in 0..n_sub {
        let f0 = (k as f64) / (n_sub as f64);
        let f1 = ((k + 1) as f64) / (n_sub as f64);
        let v0 = (v_start + (vol - v_start) * f0).max(1e-6);
        let v1 = (v_start + (vol - v_start) * f1).max(1e-6);

        // 1. Adiabatic P*V^gamma compression/expansion work from chamber volume change
        if (v0 - v1).abs() > 1e-12 {
            let v_ratio = (v0 / v1).clamp(0.5, 2.0);
            state.temp_k *= v_ratio.powf(GAMMA_AIR - 1.0);
        }

        // 2. Valve spool response lag & optional proportional pressure regulator
        let p_ch_abs = (state.air_mass_kg * R_AIR * state.temp_k / v1).max(P_ATM_PA * 0.05);
        let p_ch_gauge = p_ch_abs - P_ATM_PA;
        let is_reg_ctrl =
            state.regulated_flow_limited && !state.sealed && state.valve == ValveAction::Closed;
        let spool_target = if is_reg_ctrl {
            ((state.reg_setpoint_pa - p_ch_gauge) / 5_000.0).clamp(-1.0, 1.0)
        } else {
            match state.valve {
                ValveAction::Inflate => 1.0,
                ValveAction::Vent => -1.0,
                ValveAction::Closed => 0.0,
            }
        };
        if state.valve_tau_s > 1e-5 {
            let alpha_v = 1.0 - (-h / state.valve_tau_s).exp();
            state.spool_pos =
                (state.spool_pos + (spool_target - state.spool_pos) * alpha_v).clamp(-1.0, 1.0);
        } else {
            state.spool_pos = spool_target;
        }

        // 3. Coupled compressible valve + hose mass transfer (upstream T + physical vent ordering)
        //    + optional seam/pinhole leakage
        let mut mdot_valve = 0.0;
        let mut drawing_from_res = false;
        if state.spool_pos > 1e-4 {
            let d_eff = state.orifice_diam_m * state.spool_pos.sqrt();
            drawing_from_res = true;
            if p_res_abs >= p_ch_abs {
                mdot_valve = coupled_valve_hose_flow_at_temp_kg_s(
                    p_res_abs,
                    p_ch_abs,
                    d_eff,
                    state.hose_diam_m,
                    state.hose_len_m,
                    T_AIR_K,
                );
            } else {
                mdot_valve = -coupled_hose_valve_vent_flow_kg_s(
                    p_ch_abs,
                    p_res_abs,
                    d_eff,
                    state.hose_diam_m,
                    state.hose_len_m,
                    state.temp_k,
                );
            }
        } else if state.spool_pos < -1e-4 {
            let d_eff = state.orifice_diam_m * (-state.spool_pos).sqrt();
            if p_ch_abs >= P_ATM_PA {
                mdot_valve = -coupled_hose_valve_vent_flow_kg_s(
                    p_ch_abs,
                    P_ATM_PA,
                    d_eff,
                    state.hose_diam_m,
                    state.hose_len_m,
                    state.temp_k,
                );
            } else {
                mdot_valve = coupled_valve_hose_flow_at_temp_kg_s(
                    P_ATM_PA,
                    p_ch_abs,
                    d_eff,
                    state.hose_diam_m,
                    state.hose_len_m,
                    T_AIR_K,
                );
            }
        }
        let mut mdot_leak = 0.0;
        if state.leak_diam_m > 1e-7 {
            if p_ch_abs > P_ATM_PA + 1e-3 {
                mdot_leak = -orifice_mass_flow_at_temp_kg_s(
                    p_ch_abs,
                    P_ATM_PA,
                    state.leak_diam_m,
                    state.temp_k,
                );
            } else if p_ch_abs + 1e-3 < P_ATM_PA {
                mdot_leak =
                    orifice_mass_flow_at_temp_kg_s(P_ATM_PA, p_ch_abs, state.leak_diam_m, T_AIR_K);
            }
        }
        let m_prev = state.air_mass_kg.max(1e-9);
        let mut m_next = state.air_mass_kg + (mdot_valve + mdot_leak) * h;
        let m_atm_min = P_ATM_PA * v1 / (R_AIR * state.temp_k.max(100.0));
        // Analytic adiabatic equilibrium mass clamp accounting for first-law fill heating &
        // isentropic vent cooling so high-flow valves never ping-pong across target pressure.
        let clamp_to_target_p = |m_cand: f64, p_tgt_abs: f64| -> f64 {
            if p_ch_abs < p_tgt_abs {
                let dm_eq =
                    ((p_tgt_abs * v1 / R_AIR) - m_prev * state.temp_k) / (GAMMA_AIR * T_AIR_K);
                let m_eq = m_prev + dm_eq.max(0.0);
                m_cand.min(m_eq)
            } else if p_ch_abs > p_tgt_abs {
                let m_eq = m_prev
                    * (p_tgt_abs / p_ch_abs)
                        .clamp(0.01, 1.0)
                        .powf(1.0 / GAMMA_AIR);
                m_cand.max(m_eq)
            } else {
                m_prev
            }
        };
        if is_reg_ctrl {
            let p_set_abs =
                (P_ATM_PA + state.reg_setpoint_pa.max(MIN_GAUGE_PA)).max(P_ATM_PA * 0.05);
            m_next = clamp_to_target_p(m_next, p_set_abs);
        } else if state.spool_pos > 1e-4 {
            m_next = clamp_to_target_p(m_next, p_res_abs);
        } else if state.spool_pos < -1e-4 || state.leak_diam_m > 1e-7 {
            m_next = clamp_to_target_p(m_next, P_ATM_PA);
        }
        m_next = m_next.max(m_atm_min * 0.05).max(1e-9);
        let dm = m_next - state.air_mass_kg;
        if drawing_from_res {
            res_draw_accum += dm - mdot_leak * h;
        }
        state.air_mass_kg = m_next;

        // 4. Open-system first-law energy balance:
        //    Fill: h_in = c_p * T_res = gamma * c_v * T_res  ->  m_next*T_next = m_prev*T + gamma*T_res*dm
        //    Vent: h_out = c_p * T                           ->  T_next = T * (m_next / m_prev)^(gamma - 1)
        if dm > 1e-12 {
            state.temp_k = (m_prev * state.temp_k + dm * GAMMA_AIR * T_AIR_K) / m_next.max(1e-9);
        } else if dm < -1e-12 {
            let m_ratio = (m_next / m_prev).clamp(0.5, 1.0);
            state.temp_k *= m_ratio.powf(GAMMA_AIR - 1.0);
        }

        // 5. Physical V/A-scaled chamber wall thermal relaxation toward ambient temperature
        let area = if state.surface_area_m2 > 1e-6 {
            state.surface_area_m2
        } else {
            4.835975862 * v1.powf(2.0 / 3.0)
        };
        let tau = ((m_next * CV_AIR) / (H_WALL_W_M2_K * area)).clamp(0.05, 60.0);
        let relax_decay = (-h / tau).exp();
        state.temp_k = T_AIR_K + (state.temp_k - T_AIR_K) * relax_decay;
        state.temp_k = state.temp_k.clamp(T_AIR_K * 0.55, T_AIR_K * 2.0);
    }

    state.last_volume_m3 = vol;
    state.last_res_draw_kg = res_draw_accum;
    let avg_flow = if dt_s > 1e-9 {
        (state.air_mass_kg - m0) / dt_s
    } else {
        0.0
    };
    state.last_flow_kg_s = avg_flow;
    let gauge_pa = gauge_pressure_from_mvt(state.air_mass_kg, vol, state.temp_k);
    (gauge_pa, avg_flow)
}

/// Advance a single chamber's gas mass & gauge pressure over `dt_s` using 8 internal substeps.
/// Returns `(new_gauge_pa, average_flow_kg_s)`.
pub fn step_chamber_gas(
    state: &mut ChamberGasState,
    volume_m3: f64,
    reservoir_gauge_pa: f64,
    dt_s: f64,
) -> (f64, f64) {
    step_chamber_gas_substeps(state, volume_m3, reservoir_gauge_pa, dt_s, 8)
}
