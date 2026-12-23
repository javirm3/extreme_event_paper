# Grimshaw (1993) — MLE de la distribución de Pareto generalizada

Presentación para *Spatial point processes and extreme event analysis* (MSIAM, UGA).
Javier Rodríguez Martínez & Guillermo Gómez Tejedor.

Paper: S. D. Grimshaw (1993), *Computing Maximum Likelihood Estimates for the Generalized Pareto Distribution*,
Technometrics 35(2), 185–191.

## Contenido

| Archivo | Qué es |
|---|---|
| `grimshaw_gpd_mle.py` | Notebook marimo: repaso de la GPD, verosimilitud perfil, algoritmo de la Sección 3, ICs asintóticos, estudio de simulación, aplicación al río Nidd y **exportación de las figuras de las diapositivas** (sección 10). |
| `slides/main.tex` | Diapositivas Beamer (metropolis, paleta granate). Incluye `javi.tex` y `guille.tex`. |
| `slides/javi.tex`, `slides/guille.tex` | La parte de cada uno: cada uno edita su archivo. |
| `slides/steps.tex`, `slides/make_algorithm_steps.py` | Backup «algorithm step by step» (casos $h''(0)>0$ y $h''(0)<0$); el script genera `figs/steps_*` (`python3 make_algorithm_steps.py`). |
| `slides/figs/` | Figuras en PDF generadas por el notebook. **No editar a mano.** |
| `slides/main.pdf` | Diapositivas compiladas (lo que se sube a Moodle). |
| `TRABAJO.md` | Descripción del encargo, resumen del paper, lo que hemos hecho, resultados y tareas pendientes. |
| `requirements.txt` | Dependencias para instalar con pip (si no se usa uv). |
| `nidd.csv.d` | Picos de caudal del río Nidd > 65 m³/s, 1934–1969 (154 valores). |
| `layouts/` | Layouts de marimo del notebook. |

## Flujo de trabajo

```
grimshaw_gpd_mle.py  ──(sección 10: export)──▶  slides/figs/*.pdf  ──(\includegraphics)──▶  slides/main.pdf
```

1. Cambias el análisis en el notebook (umbral, simulación, colores…).
2. Regeneras las figuras: botón **Export figures to slides/figs** al final del notebook, o en terminal
   `uv run grimshaw_gpd_mle.py` (en modo script se exportan solas).
3. Recompilas las diapositivas (en el editor online o con `latexmk -pdf main.tex` dentro de `slides/`).
4. Commit de todo, figuras y PDF incluidos.

Las "animaciones" son overlays de Beamer: el notebook genera un fotograma por paso
(`reduction_1..4.pdf`, `algorithm_1..6.pdf`) y la diapositiva los muestra con `\only<n>{...}`.

## Ejecutar el notebook

### Con uv (recomendado)

Las dependencias están declaradas dentro del notebook (PEP 723) y `--sandbox` las instala en un entorno aislado.

```bash
# instalar uv — macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
uvx marimo edit --sandbox grimshaw_gpd_mle.py   # notebook interactivo
uv run grimshaw_gpd_mle.py                      # solo regenerar las figuras de slides/figs
```

### Sin uv (pip o conda)

Con Python ≥ 3.11, en un entorno nuevo (no el Python base de Anaconda):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

marimo edit grimshaw_gpd_mle.py    # notebook interactivo
python grimshaw_gpd_mle.py         # solo regenerar las figuras
```

Con conda: `conda create -n gpd python=3.12` → `conda activate gpd` → `pip install -r requirements.txt`.

## Compilar las diapositivas

Archivo principal: `slides/main.tex` (pdfLaTeX). Necesita el tema `metropolis` (incluido en TeX Live / MiKTeX
completos y en los editores online habituales).

```bash
cd slides && latexmk -pdf main.tex
```

## Notas

- Convención de signos: el `k` de Grimshaw es `-ξ` de Coles / `scipy.stats.genpareto` (`c = -k`).
- El PDF del paper (`B3-Computing-MLE.pdf`) no está en el repo (copyright).
