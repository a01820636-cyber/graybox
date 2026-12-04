from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from solar_engine import recomendar_equipos

app = FastAPI(title="Solar Grey-Box Expociencias API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

BASE_DIR = Path(__file__).parent


class PanelPersonalizado(BaseModel):
    marca: str = "Personalizado"
    modelo: str = "Panel Custom"
    potencia_kw: float
    area_m2: float
    precio_mxn: float
    gamma_temp: float = -0.0030
    noct: float = 45.0


class BateriaPersonalizada(BaseModel):
    marca: str = "Personalizada"
    modelo: str = "Batería Custom"
    capacidad_kwh: float
    precio_mxn: float
    dod_max: float = 0.90
    eficiencia: float = 0.95


class ConsultaSolar(BaseModel):
    latitud: float
    longitud: float
    consumo_diario_kwh: float
    area_techo_m2: float
    meta_autonomia: float = 95.0
    panel_custom: Optional[PanelPersonalizado] = None
    bateria_custom: Optional[BateriaPersonalizada] = None


@app.get("/")
def servir_frontend():
    return FileResponse(BASE_DIR / "index.html")


@app.post("/api/recomendar")
def api_recomendar(datos: ConsultaSolar):
    return recomendar_equipos(
        latitud=datos.latitud,
        longitud=datos.longitud,
        consumo_diario_kwh=datos.consumo_diario_kwh,
        area_techo_m2=datos.area_techo_m2,
        meta_autonomia=datos.meta_autonomia,
        panel_custom=datos.panel_custom.model_dump() if datos.panel_custom else None,
        bateria_custom=(
            datos.bateria_custom.model_dump() if datos.bateria_custom else None
        ),
        guardar_graficas=False,
    )
