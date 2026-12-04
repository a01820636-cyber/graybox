import hashlib
import json
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(__file__).parent / "cache_nasa"


def obtener_datos_nasa(
    latitud: float, longitud: float, anios: int = 20, usar_cache: bool = True
) -> pd.DataFrame:
    """Descarga y limpia datos diarios de NASA POWER para cualquier coordenada."""
    CACHE_DIR.mkdir(exist_ok=True)
    llave = hashlib.md5(
        f"{round(latitud, 4)}_{round(longitud, 4)}_{anios}".encode()
    ).hexdigest()[:10]
    archivo_cache = CACHE_DIR / f"nasa_{llave}.parquet"

    if usar_cache and archivo_cache.exists():
        edad_horas = (
            datetime.now(timezone.utc).timestamp() - archivo_cache.stat().st_mtime
        ) / 3600
        if edad_horas < 24:
            return pd.read_parquet(archivo_cache)

    fecha_fin = datetime.now(timezone.utc).date() - timedelta(days=2)
    fecha_inicio = fecha_fin - timedelta(days=int(anios * 365.25))

    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M_MAX",
        "community": "RE",
        "longitude": longitud,
        "latitude": latitud,
        "start": fecha_inicio.strftime("%Y%m%d"),
        "end": fecha_fin.strftime("%Y%m%d"),
        "format": "JSON",
    }
    url = f"https://power.larc.nasa.gov/api/temporal/daily/point?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url, headers={"User-Agent": "SolarGreyBoxExpociencias/1.0"}
    )

    with urllib.request.urlopen(req, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))

    fill_value = payload.get("header", {}).get("fill_value", -999.0)
    props = payload["properties"]["parameter"]

    df = pd.DataFrame(
        {
            "ALLSKY_SFC_SW_DWN": props["ALLSKY_SFC_SW_DWN"],
            "T2M_MAX": props["T2M_MAX"],
        }
    )
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.sort_index().reindex(
        pd.date_range(df.index.min(), df.index.max(), freq="D")
    )
    df.index.name = "date"

    df = df.replace(fill_value, np.nan)
    df.loc[
        (df["ALLSKY_SFC_SW_DWN"] <= 0) | (df["ALLSKY_SFC_SW_DWN"] > 12.0),
        "ALLSKY_SFC_SW_DWN",
    ] = np.nan
    df.loc[(df["T2M_MAX"] < -60.0) | (df["T2M_MAX"] > 60.0), "T2M_MAX"] = np.nan

    df = df.interpolate(method="linear", limit=3)
    doy = df.index.day_of_year
    for col in ["ALLSKY_SFC_SW_DWN", "T2M_MAX"]:
        df[col] = df[col].fillna(df.groupby(doy)[col].transform("median"))

    df = df.reset_index()
    if usar_cache:
        df.to_parquet(archivo_cache, index=False)
    return df
