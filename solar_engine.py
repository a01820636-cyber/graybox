import json
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

from nasa_client import obtener_datos_nasa

RUTA_CATALOGO = Path(__file__).parent / "catalogo.json"
DIR_GRAFICAS = Path(__file__).parent / "graficas_debug"


def _features_ciclicas(fechas: pd.Series) -> pd.DataFrame:
    doy = fechas.dt.day_of_year.to_numpy(dtype=float)
    meses = fechas.dt.month.to_numpy()
    X = pd.DataFrame(
        {
            "sin_1": np.sin(2.0 * np.pi * doy / 365.25),
            "cos_1": np.cos(2.0 * np.pi * doy / 365.25),
            "sin_2": np.sin(4.0 * np.pi * doy / 365.25),
            "cos_2": np.cos(4.0 * np.pi * doy / 365.25),
        }
    )
    for m in range(2, 13):
        X[f"mes_{m}"] = (meses == m).astype(float)
    return X


# CAJA 1: MOTOR ESTADÍSTICO GREY-BOX)


def simular_clima_greybox(
    latitud: float, longitud: float, n_sims: int = 1000, seed: int = 42
) -> dict:
    df = obtener_datos_nasa(latitud, longitud, anios=20)

    irr_min = max(0.1, float(df["ALLSKY_SFC_SW_DWN"].min()) * 0.90)
    irr_max = float(df["ALLSKY_SFC_SW_DWN"].max()) * 1.05
    temp_min = float(df["T2M_MAX"].min()) - 1.5
    temp_max = float(df["T2M_MAX"].max()) + 1.5

    X = _features_ciclicas(df["date"])
    y_irr = df["ALLSKY_SFC_SW_DWN"].to_numpy()
    y_temp = df["T2M_MAX"].to_numpy()

    corte = int(len(df) * 0.80)
    mod_irr = Ridge(alpha=1.0).fit(X.iloc[:corte], y_irr[:corte])
    mod_temp = Ridge(alpha=1.0).fit(X.iloc[:corte], y_temp[:corte])

    mae_irr = float(mean_absolute_error(y_irr[corte:], mod_irr.predict(X.iloc[corte:])))
    rmse_irr = float(
        np.sqrt(mean_squared_error(y_irr[corte:], mod_irr.predict(X.iloc[corte:])))
    )

    res_irr_train = y_irr[:corte] - mod_irr.predict(X.iloc[:corte])
    res_temp_train = y_temp[:corte] - mod_temp.predict(X.iloc[:corte])

    phi_irr = float(np.corrcoef(res_irr_train[:-1], res_irr_train[1:])[0, 1])
    phi_temp = float(np.corrcoef(res_temp_train[:-1], res_temp_train[1:])[0, 1])

    df_train_res = pd.DataFrame(
        {
            "mes": df["date"].iloc[:corte].dt.month,
            "res_irr": res_irr_train,
            "res_temp": res_temp_train,
        }
    )
    std_irr = df_train_res.groupby("mes")["res_irr"].std().to_dict()
    std_temp = df_train_res.groupby("mes")["res_temp"].std().to_dict()
    fechas_futuras = pd.Series(
        pd.date_range(df["date"].max() + pd.Timedelta(days=1), periods=365, freq="D")
    )
    X_fut = _features_ciclicas(fechas_futuras)

    base_irr = mod_irr.predict(X_fut)
    base_temp = mod_temp.predict(X_fut)

    sigma_irr_dia = np.array([std_irr[m] for m in fechas_futuras.dt.month])
    sigma_temp_dia = np.array([std_temp[m] for m in fechas_futuras.dt.month])

    rng = np.random.default_rng(seed)
    eps_irr = np.zeros((n_sims, 365))
    eps_temp = np.zeros((n_sims, 365))
    eps_irr[:, 0] = rng.normal(0.0, sigma_irr_dia[0], size=n_sims)
    eps_temp[:, 0] = rng.normal(0.0, sigma_temp_dia[0], size=n_sims)

    esc_irr = np.sqrt(max(0.0, 1.0 - phi_irr**2))
    esc_temp = np.sqrt(max(0.0, 1.0 - phi_temp**2))

    for t in range(1, 365):
        eps_irr[:, t] = phi_irr * eps_irr[:, t - 1] + esc_irr * rng.normal(
            0.0, sigma_irr_dia[t], size=n_sims
        )
        eps_temp[:, t] = phi_temp * eps_temp[:, t - 1] + esc_temp * rng.normal(
            0.0, sigma_temp_dia[t], size=n_sims
        )

    irr_sim = np.clip(base_irr + eps_irr, irr_min, irr_max)
    temp_sim = np.clip(base_temp + eps_temp, temp_min, temp_max)

    return {
        "fechas": [str(f.date()) for f in fechas_futuras],
        "base_irr": base_irr,
        "irr_sim": irr_sim,
        "temp_sim": temp_sim,
        "irr_p10": np.percentile(irr_sim, 10, axis=0),
        "irr_p50": np.percentile(irr_sim, 50, axis=0),
        "irr_p90": np.percentile(irr_sim, 90, axis=0),
        "metricas": {
            "mae_irr": round(mae_irr, 3),
            "rmse_irr": round(rmse_irr, 3),
            "phi_irr": round(phi_irr, 3),
            "phi_temp": round(phi_temp, 3),
            "limites_irr": [round(irr_min, 2), round(irr_max, 2)],
            "limites_temp": [round(temp_min, 1), round(temp_max, 1)],
        },
    }


# ==============================================================================
# CAJA 2: FÍSICA PV Y SIMULACIÓN DEL TINACO (Batería día por día)
# ==============================================================================
def simular_fisica_sistema(
    clima: dict,
    panel: dict,
    n_paneles: int,
    bateria: dict,
    n_baterias: int,
    consumo_diario_kwh: float,
    performance_ratio: float = 0.85,
) -> dict:
    irr_sim = clima["irr_sim"]
    temp_sim = clima["temp_sim"]

    # Conversión de irradiación diaria (kWh/m²/día) a irradiancia efectiva (W/m²) bajo 5.0 Horas Sol Pico
    irradiancia_efectiva_wm2 = (irr_sim * 1000.0) / 5.0
    t_celda = temp_sim + ((panel["noct"] - 20.0) / 800.0) * irradiancia_efectiva_wm2
    factor_temp = 1.0 + panel["gamma_temp"] * (t_celda - 25.0)
    energia_total = (
        irr_sim * (panel["potencia_kw"] * n_paneles) * factor_temp * performance_ratio
    )

    cap_total = bateria["capacidad_kwh"] * n_baterias
    soc_min = cap_total * (1.0 - bateria["dod_max"])
    ef = bateria["eficiencia"]

    n_sims, n_dias = energia_total.shape
    soc = np.full(n_sims, cap_total * 0.50)
    historial_soc = np.zeros((n_sims, n_dias))
    dias_cubiertos = np.zeros(n_sims)

    consumo_dia = consumo_diario_kwh * 0.55
    consumo_noche = consumo_diario_kwh * 0.45

    for d in range(n_dias):
        # 1. Bloque diurno: generación solar menos consumo de día
        balance_dia = energia_total[:, d] - consumo_dia
        delta_dia = np.where(balance_dia >= 0, balance_dia * ef, balance_dia / ef)
        soc_tarde = np.clip(soc + delta_dia, soc_min, cap_total)

        # 2. Bloque nocturno: sin sol, la batería cubre sola el 45% nocturno
        soc_nuevo = soc_tarde - (consumo_noche / ef)
        dias_cubiertos += (soc_nuevo >= soc_min).astype(float)
        soc = np.clip(soc_nuevo, soc_min, cap_total)
        historial_soc[:, d] = (soc / cap_total) * 100.0

    autonomias = (dias_cubiertos / n_dias) * 100.0
    return {
        "autonomia_p10": round(float(np.percentile(autonomias, 10)), 2),
        "autonomia_p50": round(float(np.percentile(autonomias, 50)), 2),
        "prob_meta_95": round(float((autonomias >= 95.0).mean() * 100.0), 1),
        "tinaco_p10": np.round(np.percentile(historial_soc, 10, axis=0), 1).tolist(),
        "tinaco_p50": np.round(np.percentile(historial_soc, 50, axis=0), 1).tolist(),
        "soc_min_pct": round((1.0 - bateria["dod_max"]) * 100.0, 1),
    }


# ==============================================================================
# CAJA 3: RECOMENDADOR COMERCIAL (Techo m² + Catálogo + Equipos Custom)
# ==============================================================================
def recomendar_equipos(
    latitud: float,
    longitud: float,
    consumo_diario_kwh: float,
    area_techo_m2: float,
    meta_autonomia: float = 95.0,
    panel_custom: Optional[dict] = None,
    bateria_custom: Optional[dict] = None,
    guardar_graficas: bool = False,
) -> dict:
    catalogo = json.loads(RUTA_CATALOGO.read_text(encoding="utf-8"))
    factor_espacio = catalogo["factor_espacio_instalacion"]

    paneles = list(catalogo["paneles"])
    if panel_custom:
        paneles.append({**panel_custom, "es_custom": True})

    baterias = list(catalogo["baterias"])
    if bateria_custom:
        baterias.append({**bateria_custom, "es_custom": True})

    clima = simular_clima_greybox(latitud, longitud)
    opciones_viables = []
    descartadas_espacio = []

    for panel in paneles:
        area_por_panel = panel["area_m2"] * factor_espacio
        max_paneles_techo = int(area_techo_m2 // area_por_panel)

        if max_paneles_techo < 1:
            descartadas_espacio.append(
                f"{panel['marca']} {panel['modelo']} (requiere mín. {area_por_panel:.1f} m²)"
            )
            continue

        # Usa todos los paneles que quepan en el techo (con tope de seguridad en 30)
        # y evalúa de 1 a 5 baterías (donde realmente vale la pena buscar)
        tope_paneles = max(1, min(max_paneles_techo, 30))
        for n_pan in range(1, tope_paneles + 1):
            for bat in baterias:
                for n_bat in range(1, 6):
                    sim = simular_fisica_sistema(
                        clima=clima,
                        panel=panel,
                        n_paneles=n_pan,
                        bateria=bat,
                        n_baterias=n_bat,
                        consumo_diario_kwh=consumo_diario_kwh,
                    )
                    costo_total = round(
                        n_pan * panel["precio_mxn"] + n_bat * bat["precio_mxn"], 2
                    )
                    area_usada = round(n_pan * area_por_panel, 2)

                    opciones_viables.append(
                        {
                            "panel_nombre": f"{panel['marca']} {panel['modelo']}",
                            "n_paneles": n_pan,
                            "kwp": round(n_pan * panel["potencia_kw"], 2),
                            "area_usada_m2": area_usada,
                            "pct_techo_usado": round(
                                (area_usada / area_techo_m2) * 100.0, 1
                            )
                            if area_techo_m2 > 0
                            else 0.0,
                            "bateria_nombre": f"{bat['marca']} {bat['modelo']}",
                            "n_baterias": n_bat,
                            "capacidad_kwh": round(n_bat * bat["capacidad_kwh"], 2),
                            "costo_mxn": costo_total,
                            "autonomia_p10": sim["autonomia_p10"],
                            "autonomia_p50": sim["autonomia_p50"],
                            "prob_meta_95": sim["prob_meta_95"],
                            "cumple_meta": sim["autonomia_p10"] >= meta_autonomia,
                            "es_custom": bool(
                                panel.get("es_custom") or bat.get("es_custom")
                            ),
                            "tinaco_p10": sim["tinaco_p10"],
                            "tinaco_p50": sim["tinaco_p50"],
                            "soc_min_pct": sim["soc_min_pct"],
                        }
                    )

    cumplen = sorted(
        [o for o in opciones_viables if o["cumple_meta"]], key=lambda x: x["costo_mxn"]
    )
    no_cumplen = sorted(
        [o for o in opciones_viables if not o["cumple_meta"]],
        key=lambda x: (-x["autonomia_p10"], x["costo_mxn"]),
    )
    ranking = cumplen + no_cumplen

    # Asegurar que si hay equipo custom viable, aparezca visible en el top aunque no entre en los primeros 8
    top_8 = ranking[:30]
    if (panel_custom or bateria_custom) and not any(o["es_custom"] for o in top_8):
        mejor_custom = next((o for o in ranking if o["es_custom"]), None)
        if mejor_custom:
            top_8 = top_8[:7] + [mejor_custom]

    mejor = top_8[0] if top_8 else None

    if guardar_graficas and mejor:
        _generar_graficas_debug(clima, mejor)

    return {
        "metricas_clima": clima["metricas"],
        "fechas": clima["fechas"],
        "curva_solar": {
            "base": np.round(clima["base_irr"], 2).tolist(),
            "p10": np.round(clima["irr_p10"], 2).tolist(),
            "p50": np.round(clima["irr_p50"], 2).tolist(),
            "p90": np.round(clima["irr_p90"], 2).tolist(),
        },
        "mejor_opcion": mejor,
        "top_opciones": top_8,
        "descartadas_espacio": descartadas_espacio,
    }


def _generar_graficas_debug(clima: dict, mejor_opcion: dict):
    """Genera tus PNGs locales para auditoría personal sin afectar la web."""
    DIR_GRAFICAS.mkdir(exist_ok=True)
    dias = np.arange(365)

    plt.figure(figsize=(11, 4))
    plt.fill_between(
        dias,
        clima["irr_p10"],
        clima["irr_p90"],
        alpha=0.25,
        label="Banda Monte Carlo (P10 - P90)",
    )
    plt.plot(
        dias,
        clima["base_irr"],
        "--",
        linewidth=1.5,
        label="Curva Determinística (Ridge + Fourier)",
    )
    plt.plot(dias, clima["irr_p50"], linewidth=1.2, label="Mediana Simulada (P50)")
    plt.title("Pronóstico Grey-Box de Irradiancia (365 días)")
    plt.ylabel("kWh / m² / día")
    plt.xlabel("Día proyectado")
    plt.legend()
    plt.tight_layout()
    plt.savefig(DIR_GRAFICAS / "1_clima_greybox.png", dpi=150)
    plt.close()

    plt.figure(figsize=(11, 4))
    plt.plot(dias, mejor_opcion["tinaco_p50"], label="Carga Batería Año Normal (P50)")
    plt.plot(
        dias,
        mejor_opcion["tinaco_p10"],
        label="Carga Batería Año Nublado (P10)",
        color="tab:orange",
    )
    plt.axhline(
        mejor_opcion["soc_min_pct"],
        color="red",
        linestyle="--",
        label=f"Límite seguro DoD ({mejor_opcion['soc_min_pct']}%)",
    )
    plt.title(
        f"Simulación del 'Tinaco': {mejor_opcion['n_paneles']}x {mejor_opcion['panel_nombre']} + {mejor_opcion['n_baterias']}x {mejor_opcion['bateria_nombre']}"
    )
    plt.ylabel("Nivel de carga (%)")
    plt.xlabel("Día del año")
    plt.ylim(0, 105)
    plt.legend()
    plt.tight_layout()
    plt.savefig(DIR_GRAFICAS / "2_tinaco_bateria.png", dpi=150)
    plt.close()
    print(f"Gráficas guardadas en: {DIR_GRAFICAS}/")
