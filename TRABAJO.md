# Trabajo: presentación del paper de Grimshaw (1993)

## El encargo

Evaluación oral de *Spatial point processes and extreme event analysis* (MSIAM, UGA), por parejas
(Javier Rodríguez Martínez & Guillermo Gómez Tejedor):

- **10 min de presentación + 10 min de preguntas.** El tiempo se corta a los 10 minutos.
- Presentar el paper: contexto, metodología, resultados, limitaciones…
- Si el método es fácil de implementar (o ya está en un paquete), **ilustrarlo con datos simulados o con un
  dataset distinto al del paper**.
- **Entrega:** PDF de la presentación en Moodle **antes del 6 de enero, 18:00** (lo sube solo uno del grupo).

## El paper en pocas líneas

S. D. Grimshaw, *Computing Maximum Likelihood Estimates for the Generalized Pareto Distribution*,
Technometrics 35(2), 1993.

- La **GPD** modela excesos sobre un umbral (peaks-over-threshold). El estimador de máxima verosimilitud (MLE)
  es el preferido, pero no tiene forma cerrada y la optimización 2-D en $(k,\alpha)$ es delicada: el soporte depende
  de los parámetros, la verosimilitud no está acotada si $k>1$ y el MLE puede no existir.
- **Idea clave (Davison 1984):** con $\theta=k/\alpha$, el $\hat k$ óptimo es explícito,
  $\hat k(\theta)=-\frac1n\sum\ln(1-\theta X_i)$, así que basta una **búsqueda 1-D** de las raíces de $h(\theta)$.
- **Teorema:** todas las raíces están en $(\theta_L,0)\cup(0,1/X_{(n)})$ con $\theta_L=2(X_{(1)}-\bar X)/X_{(1)}^2$, y el
  signo de $h''(0)=\frac1n\sum X_i^2-2\bar X^2$ indica la paridad del número de raíces a cada lado.
- **Algoritmo (Sección 3):** Newton–Raphson acotado + bisección en esos intervalos, evaluar los candidatos y compararlos con
  el valor en la frontera $k=1$. Devuelve el MLE o dice que **no existe**.
- **Ejemplo:** 15 fibras de nylon, con $\hat k=0.117698$ y $\hat\alpha=0.283040$.

> Convención: el $k$ de Grimshaw es $-\xi$ de Coles / `scipy` (`genpareto(c=-k, scale=alpha)`).

## Lo que hemos hecho

### 1. Notebook completo: `grimshaw_gpd_mle.py`

Notebook marimo interactivo para entender el paper:

1. Repaso de la GPD con sliders para $k$ y $\alpha$.
2. Datos de la Tabla 1 y Figura 1 (KDE de Epanechnikov con reflexión en 0).
3. Superficie 2-D de log-verosimilitud y por qué es difícil.
4. Reducción a 1-D: un slider en $\theta$ que muestra la recta $\alpha=k/\theta$, la cresta de máximos y la verosimilitud perfil.
5. $h(\theta)$, cotas $\theta_L$ y $\theta_U$, y las raíces (máximo local vs mínimo local).
6. Algoritmo de la Sección 3 implementado y traza paso a paso.
7. ICs asintóticos para $k$, $\alpha$ y el extremo superior $Q(1)=\alpha/k$, y la Figura 2.
8. Estudio de simulación con sliders para $k$ y el número de réplicas.
9. Aplicación al **río Nidd** con elección del umbral, QQ-plot y niveles de retorno.
10. Conclusiones y limitaciones.

### 2. Diapositivas: `grimshaw_slides.py` (+ `layouts/grimshaw_slides.slides.json`)

Presentación reveal.js de ~10 min (12 diapositivas + 1 de reserva), con notas del orador y tiempos:

| # | Diapositiva | Tiempo aprox. |
|---|---|---|
| 1 | Título | 0:20 |
| 2 | Contexto: excesos sobre umbral y GPD | 0:50 |
| 3 | Por qué el MLE es difícil | 0:50 |
| 4 | **Animación:** reducción 2-D → 1-D con $\theta=k/\alpha$ | 1:15 |
| 5 | Raíces de $h(\theta)$ y el teorema | 0:55 |
| 6 | El algoritmo (Sección 3) | 0:45 |
| 7 | **Animación:** el algoritmo funcionando sobre los datos del paper | 1:00 |
| 8 | Resultados: todo reproducido | 0:40 |
| 9 | Estudio de simulación | 1:00 |
| 10 | Aplicación: río Nidd | 1:00 |
| 11 | Limitaciones (con *fragment*) | 0:55 |
| 12 | Conclusión y referencias | 0:25 |
| ↓ | Reserva: por qué $\hat k(\theta)$ es explícito | (preguntas) |

Las animaciones son **SVG generados en Python con SMIL**, en bucle:

- **Reducción de dimensión:** la recta $k/\alpha=\theta$ gira por el origen, el punto óptimo recorre la cresta y a la derecha
  se dibuja la verosimilitud perfil $L(\theta)$ hasta llegar al MLE ★.
- **Algoritmo en acción:** Newton desde $\theta_L$ se desliza hasta $-\varepsilon$ (no hay raíz negativa). En el lado positivo,
  Newton desde $\theta_U$ encuentra $\theta_3$ (mínimo local, $k>1$) y la bisección en $(\varepsilon,\theta_3)$ converge a
  $\theta_4=0.4158$, es decir al MLE.

### 3. Resultados principales

- **Reproducción exacta** de todos los números del paper: $\theta_L=-3994.490358$, $h''(0)=-0.008455$,
  $\hat k=0.117698$, $\hat\alpha=0.283040$, $L=5.697968$, $L_b=1.985838$, $\hat Q(1)=2.4048$ y su cota superior al 95 %,
  9.0995. La raíz $\theta_3$, pegada a la singularidad, difiere un poco del paper por precisión numérica; es irrelevante.
- **Corrección necesaria:** el Newton "literal" desde $\theta_L$ (que puede valer $\approx-10^5$) se pasa de largo y falla en
  ~15 % de las muestras con cola pesada ($k=-0.3$, $n=100$). Con la versión con salvaguarda de bisección (`rtsafe` de
  Numerical Recipes, que cita el paper) coincide en ~99.9 % con un barrido exhaustivo de raíces y nunca obtiene menos
  verosimilitud que `scipy.stats.genpareto.fit`.
- **Simulación ($k=0.2$):** el MLE no existe en ~44 % de las muestras con $n=10$, 22 % con $n=15$ y 0 % desde $n=50$
  (la observación de Hosking & Wallis). Scipy devuelve un número igualmente, sin avisar. La cobertura del IC de Wald al
  95 % para $k$ es ~60–80 % con $n\le50$, ~89 % con $n=200$ y ~93 % con $n=1000$.
- **Río Nidd** (154 picos > 65 m³/s, 1934–1969): $\hat k$ depende mucho del umbral, entre −0.3 y −0.45 (cola pesada)
  si $u<90$ y entre 0 y 0.25 si $u\ge100$. Con $u=110$ (31 excesos) sale $\hat k=0.070$, $\hat\alpha=56.4$ y una avenida
  de 100 años ≈ 327 m³/s (IC 95 % [224, 430]).

### 4. Decisiones tomadas

- Datos: Tabla 1 del paper, datos simulados y el río Nidd (`nidd.csv.d`, ya usado en el curso). Los datos de lluvia de
  Cévennes no están en la carpeta (solo las coordenadas de las estaciones) y decidimos no descargar datos de Météo-France.
- Herramientas: Python (numpy, scipy, matplotlib) y marimo, sin PyTorch.

## Pendiente

- [ ] Exportar el PDF de las diapositivas y subirlo a Moodle antes del **6 de enero, 18:00** (comando en `README.md`).
      En el PDF las animaciones salen como imagen fija.
- [ ] Ensayar con cronómetro: las notas suman ~9:55.
- [ ] Repartir las diapositivas entre los dos.
- [ ] Preparar respuestas a preguntas probables: ¿por qué $k\le1$? ¿qué pasa si $k>1/2$? ¿cómo elegir el umbral?
      ¿por qué no usar scipy directamente? ¿PWM vs MLE?
