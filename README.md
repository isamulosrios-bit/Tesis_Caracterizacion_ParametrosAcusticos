# 🔬 Caracterización Acústica de Materiales Porosos mediante Elementos Finitos (FEniCSx) y Validación Experimental en Tubo de Impedancia (ISO 10534-2)

* **👤 Autor:** Álvaro Samuel Flores Varas  
* **🎓 Tesis:** Memoria de Título en Ingeniería en Construcción  
* **👨‍🏫 Docentes Guía:** Ph.D. Uwe Mühlich Mühlich (Patrocinante) & Ph.D. Rodolfo Venegas Castillo (Copatrocinante)  
* **🏢 Institución:** Universidad Austral de Chile (UACh), Valdivia, Chile  

---

## 1. 📝 Resumen del Proyecto

Este repositorio contiene el desarrollo computacional y los modelos numéricos de la memoria de titulación orientada a la **caracterización acústica no destructiva de materiales porosos absorbentes** (espuma de melamina de referencia **Basotect G+** y **mezclas asfálticas porosas**).

El flujo de trabajo articula tres pilares metodológicos bajo la norma **ISO 10534-2**:
* **📐 Modelación Analítica Directa (Ground Truth):** Formulación constitutiva semi-fenomenológica de **Johnson–Champoux–Allard (JCA)** y propagación estratificada mediante el **Método de Matrices de Transferencia (TMM)**.
* **💻 Simulación Numérico-Variacional (FEM):** Resolución de la ecuación de Helmholtz heterogénea por tramos en forma conservativa en **FEniCSx/DOLFINx** con soporte de aritmética compleja en **PETSc** (`complex128`).
* **🔄 Algoritmos Inversos, Fusión Espectral y Optimización:** Reconstrucción de la impedancia característica compleja \(Z_c(\omega)\) y el número de onda complejo \(k_c(\omega)\) mediante el **Método de Dos Cavidades (Utsuno)** y configuraciones de **Tres Micrófonos** (sin cavidad y con cavidad posterior), empleando desenvolvimiento continuo de fase (`unwrap`), **fusión espectral sigmoidal** y optimización no lineal restringida (**L-BFGS-B** en `SciPy`) para recuperar los cinco parámetros macroestructurales JCA (\(\phi, \sigma, \alpha_\infty, \Lambda, \Lambda'\)).

---

## 2. 🧮 Formulación Variacional del Problema

El dominio acústico heterogéneo por tramos \(\Omega_{\text{dom}} = \Omega_{\text{aire}} \cup \Omega_{\text{poroso}}\) (tubo aguas arriba + muestra porosa JCA + cavidad trasera de aire) se resuelve mediante la formulación débil de la ecuación de Helmholtz en forma conservativa:

\[\int_{\Omega_{\text{dom}}} \frac{1}{\rho(\mathbf{x})} \nabla P \cdot \nabla q \, \mathrm{d}\Omega - \int_{\Omega_{\text{dom}}} \frac{\omega^2}{K(\mathbf{x})} P \, q \, \mathrm{d}\Omega + \int_{\Gamma_{\text{in}}} \frac{j k_0}{\rho_0} P \, q \, \mathrm{d}S - \int_{\Gamma_{\text{out}}} \frac{\omega \tan(k_0 L)}{\rho_0 c_0} P \, q \, \mathrm{d}S = \int_{\Gamma_{\text{in}}} \frac{2 j k_0 P_{\text{in}}}{\rho_0} q \, \mathrm{d}S\]

* En las celdas porosas (\(\Omega_{\text{poroso}}\)), \(\rho(\mathbf{x})\) y \(K(\mathbf{x})\) adoptan las funciones complejas \(\rho_{\text{eq}}(\omega)\) y \(K_{\text{eq}}(\omega)\) del modelo JCA asignadas mediante espacios discontinuos `DG0`.
* En las simulaciones con discretización física completa de la cavidad posterior cerrada por pared rígida (\(\frac{\partial P}{\partial n} = 0\)), la integral sobre \(\Gamma_{\text{out}}\) se anula de forma natural.

---

## 📂 3. Estructura del Repositorio

```text
├── README.md                              # Documentación oficial del proyecto de tesis
├── .gitignore                             # Exclusión de archivos auxiliares LaTeX e imágenes
├── JCA_TMMUtsuno_FEMUtsuno.py             # Verificación Método de Dos Cavidades (JCA vs. TMM vs. FEM)
├── JCA_TMM_FEM3microfonos.py              # Verificación Método de Tres Micrófonos sin cavidad (L = 0)
├── JCA_TMM_FEM3micro+1cavidad.py          # Verificación Método de Tres Micrófonos con cavidad (L > 0)
├── Recu_parametros_FEM_JCA.py             # Gemelo numérico: fusión sigmoidal e inversión L-BFGS-B (5 parámetros JCA)
└── Tesis_Caracterizacion_Acustica/
    ├── Tesis_Oficial.tex                  # Código fuente LaTeX del manuscrito de memoria
    ├── Tesis_Oficial.bib                  # Base bibliográfica BibLaTeX (estilo Harvard)
    └── Tesis_Oficial.pdf                  # Documento compilado actualizado
```

---

## ⚙️ 4. Requisitos e Instalación

Para ejecutar las simulaciones numéricas es necesario contar con un entorno de Python configurado con soporte de números complejos en **DOLFINx** y **PETSc** (`fenics-complex`).

### 🔹 Paso 1: Activar el entorno Conda con soporte complejo
```bash
conda activate fenics-complex
```

### 🔹 Paso 2: Dependencias científicas requeridas
```bash
pip install numpy scipy matplotlib mpi4py petsc4py ufl fenics-dolfinx
```

---

## 🚀 5. Instrucciones de Ejecución y Resultados de Verificación

Cada script de verificación puede ejecutarse de manera independiente desde la terminal en el rango de banda ancha ($100\text{ Hz} - 3500\text{ Hz}$) para la espuma de melamina de referencia **Basotect G+**:

```bash
# 1. Verificación del Método de Dos Cavidades (Utsuno)
python JCA_TMMUtsuno_FEMUtsuno.py

# 2. Verificación del Método de Tres Micrófonos sin cavidad posterior (L = 0)
python JCA_TMM_FEM3microfonos.py

# 3. Verificación del Método de Tres Micrófonos con cavidad posterior (L > 0)
python JCA_TMM_FEM3micro+1cavidad.py

# 4. Gemelo numérico completo: fusión sigmoidal e inversión de los 5 parámetros JCA
python Recu_parametros_FEM_JCA.py
```

### 📊 Resumen de Precisión Numérica Alcanzada ($E_{L_2}$)
* **Dos Cavidades ($L_1 = 20\text{ mm}$, $L_2 = 40\text{ mm}$, elementos $P_1$):** Error $E_{L_2} = 0{,}0009\,\%$ en $Z_c(\omega)$ y $0{,}0042\,\%$ en $k_c(\omega)$.
* **Tres Micrófonos sin cavidad ($L = 0$, elementos $P_2$):** Error $E_{L_2} = 2{,}13 \times 10^{-7}\,\%$ en $Z_c(\omega)$ y $2{,}50 \times 10^{-8}\,\%$ en $k_c(\omega)$.
* **Tres Micrófonos con cavidad ($L = 20\text{ mm}$, elementos $P_2$):** Error $E_{L_2} = 1{,}86 \times 10^{-7}\,\%$ en $Z_c(\omega)$ y $2{,}71 \times 10^{-8}\,\%$ en $k_c(\omega)$.
* **Recuperación Inversa (L-BFGS-B tras fusión sigmoidal a $f_{\text{cross}} = 800\text{ Hz}$):** Errores relativos inferiores a $8{,}5 \times 10^{-6}\,\%$ en los cinco parámetros macroestructurales ($\phi, \sigma, \alpha_\infty, \Lambda, \Lambda'$).
