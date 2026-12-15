# Grimshaw (1993) — MLE de la distribución de Pareto generalizada

Presentación para *Spatial point processes and extreme event analysis* (MSIAM, UGA).
Javier Rodríguez Martínez & Guillermo Gómez Tejedor.

Paper: S. D. Grimshaw (1993), *Computing Maximum Likelihood Estimates for the Generalized Pareto Distribution*,
Technometrics 35(2), 185–191.

## Contenido

| Archivo | Qué es |
|---|---|
| `grimshaw_gpd_mle.py` | Notebook marimo completo: repaso de la GPD, verosimilitud perfil, algoritmo de la Sección 3, ICs asintóticos, estudio de simulación y aplicación al río Nidd. Interactivo (sliders). |
| `grimshaw_slides.py` | Diapositivas (reveal.js) de 10 minutos, con animaciones SVG y notas del orador. |
| `layouts/grimshaw_slides.slides.json` | Layout de las diapositivas: tipo de cada celda (slide / fragment / skip / sub-slide), notas del orador y transición. |
| `TRABAJO.md` | Descripción del encargo, resumen del paper, lo que hemos hecho, resultados y tareas pendientes. |
| `requirements.txt` | Dependencias para instalar con pip (si no se usa uv). |
| `nidd.csv.d` | Picos de caudal del río Nidd > 65 m³/s, 1934–1969 (154 valores). |

## Requisitos

Solo hace falta [uv](https://docs.astral.sh/uv/). Las dependencias (marimo, numpy, scipy, pandas, matplotlib)
están declaradas dentro de cada notebook (PEP 723) y `--sandbox` las instala en un entorno aislado.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

## Uso

Desde esta carpeta:

```bash
# Notebook completo, editable
uvx marimo edit --sandbox grimshaw_gpd_mle.py

# Diapositivas en modo presentación (se abren en el navegador)
uvx marimo run --sandbox grimshaw_slides.py

# Editar las diapositivas (vista "Slides" en el menú de layout, arriba a la derecha)
uvx marimo edit --sandbox grimshaw_slides.py
```

En las diapositivas: flechas ← → para avanzar, ↓ para la diapositiva de reserva bajo la conclusión.
La primera carga tarda ~20 s (el estudio de simulación se calcula al arrancar).
Las animaciones son SVG generados en Python (SMIL) y se repiten en bucle.

### Sin uv (pip o conda)

Con Python ≥ 3.11:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

marimo edit grimshaw_gpd_mle.py    # notebook
marimo run grimshaw_slides.py      # diapositivas
```

Con conda: `conda create -n gpd python=3.12` → `conda activate gpd` → `pip install -r requirements.txt`, y los mismos comandos `marimo`.

## Exportar a PDF (para Moodle)

```bash
uvx --with nbformat --with nbconvert --with playwright marimo export pdf --sandbox \
    grimshaw_slides.py -o grimshaw_slides.pdf --as=slides --raster-server=live
```

Requiere Chromium para Playwright (`uvx playwright install chromium`). En el PDF las animaciones
salen como una imagen fija.

## Notas

- Convención de signos: el `k` de Grimshaw es `-ξ` de Coles / `scipy.stats.genpareto` (`c = -k`).
- El PDF del paper no está en el repo (copyright).
