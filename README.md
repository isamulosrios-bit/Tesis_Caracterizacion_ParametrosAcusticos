# 🔬 Caracterización Acústica de Materiales Porosos mediante Elementos Finitos (FEniCSx) y Proyección Experimental en Tubo de Impedancia (ISO 10534-2:2023)

* **👤 Autor:** Álvaro Samuel Flores Varas  
* **🎓 Tesis:** Memoria de Título en Ingeniería en Construcción  
* **👨‍🏫 Docentes Guía:** Ph.D. Uwe Mühlich Mühlich (Patrocinante) & Ph.D. Rodolfo Venegas Castillo (Copatrocinante)  
* **🏢 Institución:** Universidad Austral de Chile (UACh), Valdivia, Chile  
* **💰 Financiamiento:** Proyecto Fondecyt Regular N.º 1250496 (ANID, Chile)

---

## 1. 📝 Resumen del Proyecto

Este repositorio contiene el desarrollo computacional y los modelos numéricos de la memoria de titulación orientada a la **caracterización acústica no destructiva de materiales porosos absorbentes** (espuma de melamina de referencia **Basotect G+** y proyección hacia **mezclas asfálticas porosas — MAP**).

El flujo de trabajo articula tres pilares metodológicos vinculados al método de función de transferencia de la norma vigente **ISO 10534-2:2023**:
* **📐 Modelación Analítica Directa (Ground Truth):** Formulación constitutiva semi-fenomenológica de **Johnson–Champoux–Allard (JCA)** y propagación estratificada mediante el **Método de Matrices de Transferencia (TMM)**.
* **💻 Simulación Numérico-Variacional (FEM):** Resolución de la ecuación de Helmholtz heterogénea por tramos en forma conservativa en **FEniCSx/DOLFINx** con soporte de aritmética compleja en **PETSc** (`complex128`).
* **🔄 Algoritmos Inversos, Fusión Espectral y Optimización:** Reconstrucción de la impedancia característica compleja \(Z_c(\omega)\) y el número de onda complejo \(k_c(\omega)\) mediante extensiones analítico-experimentales: el **Método de Dos Cavidades (Utsuno)** y configuraciones de **Tres Micrófonos** (sin cavidad y con cavidad posterior), empleando desenvolvimiento continuo de fase (`unwrap`), **fusión espectral sigmoidal** y optimización no lineal acotada (**L-BFGS-B** en `SciPy`) para recuperar los cinco parámetros macroestructurales JCA ( \(\phi, \sigma_0, \alpha_\infty, \Lambda_v, \Lambda_t\) ).

---

## 2. 🧮 Formulación Variacional del Problema

El dominio acústico heterogéneo por tramos \(\Omega_{\text{dom}} = \Omega_{\text{aire}} \cup \Omega_{\text{poroso}}\) (tramo de aire en la sección de incidencia + muestra porosa JCA + cavidad posterior de aire) se resuelve mediante la formulación débil de la ecuación de Helmholtz en forma conservativa:

\[\int_{\Omega_{\text{dom}}} \frac{1}{\rho(\mathbf{x})} \nabla P \cdot \nabla q \, \mathrm{d}\Omega - \int_{\Omega_{\text{dom}}} \frac{\omega^2}{K(\mathbf{x})} P \, q \, \mathrm{d}\Omega + \int_{\Gamma_{\text{in}}} \frac{j k_0}{\rho_0} P \, q \, \mathrm{d}S - \int_{\Gamma_{\text{out}}} \frac{\omega \tan(k_0 L)}{\rho_0 c_0} P \, q \, \mathrm{d}S = \int_{\Gamma_{\text{in}}} \frac{2 j k_0 P_{\text{in}}}{\rho_0} q \, \mathrm{d}S\]

* En las celdas porosas ( \(\Omega_{\text{poroso}}\) ), \(\rho(\mathbf{x})\) y \(K(\mathbf{x})\) adoptan las funciones complejas \(\rho_{\text{eq}}(\omega)\) y \(K_{\text{eq}}(\omega)\) del modelo JCA asignadas mediante espacios discontinuos `DG0`.
* En las simulaciones con discretización física completa de la cavidad posterior cerrada por pared rígida ( \(\frac{\partial P}{\partial n} = 0\) ), la integral sobre \(\Gamma_{\text{out}}\) se anula de forma natural.

---

## 📂 3. Estructura del Repositorio

```text
├── README.md                              # Documentación oficial del proyecto de tesis
├── .gitignore                             # Exclusión de archivos auxiliares LaTeX e imágenes
├── JCA_TMMUtsuno_FEMUtsuno.py             # Verificación Método de Dos Cavidades (JCA vs. TMM vs. FEM)
├── JCA_TMM_FEM3microfonos.py              # Verificación Método de Tres Micrófonos sin cavidad (L = 0)
├── JCA_TMM_FEM3micro+1cavidad.py          # Verificación Método de Tres Micrófonos con cavidad (L = 20 mm)
├── Recu_parametros_FEM_JCA.py             # Gemelo numérico: fusión sigmoidal e inversión L-BFGS-B (5 parámetros JCA)
└── Tesis_Caracterizacion_Acustica/
    ├── Tesis_Oficial.tex                  # Código fuente LaTeX del manuscrito de memoria
    ├── Tesis_Oficial.bib                  # Base bibliográfica BibLaTeX (estilo Harvard)
    └── Tesis_Oficial.pdf                  # Documento compilado final (97 páginas)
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

Cada script de verificación puede ejecutarse de manera independiente desde la terminal en el rango de banda ancha ( $100\text{ Hz} - 3500\text{ Hz}$, $341$ frecuencias con $\Delta f = 10\text{ Hz}$, paso de malla $h = 0{,}25\text{ mm}$ ) para una probeta de $d = 20\text{ mm}$ de espuma de melamina de referencia **Basotect G+**:

```bash
# 1. Verificación del Método de Dos Cavidades (Utsuno)
python JCA_TMMUtsuno_FEMUtsuno.py

# 2. Verificación del Método de Tres Micrófonos sin cavidad posterior (L = 0)
python JCA_TMM_FEM3microfonos.py

# 3. Verificación del Método de Tres Micrófonos con cavidad posterior (L = 20 mm)
python JCA_TMM_FEM3micro+1cavidad.py

# 4. Gemelo numérico completo: fusión sigmoidal e inversión de los 5 parámetros JCA
python Recu_parametros_FEM_JCA.py
```

### 📊 Resumen de Precisión Numérica Alcanzada (Norma $\|\cdot\|_2$)
* **Dos Cavidades ( $L_1 = 0\text{ mm}$, $L_2 = 20\text{ mm}$, elementos $P_1$, vs. `TMM+Utsuno` ):** Error relativo de **$0{,}00059\,\%$** en $Z_c(\omega)$ y **$0{,}00334\,\%$** en $k_c(\omega)$.
* **Tres Micrófonos sin cavidad ( $L = 0\text{ mm}$, elementos $P_2$, vs. JCA exacto ):** Error relativo de **$1{,}4056 \times 10^{-7}\,\%$** en $Z_c(\omega)$ y **$1{,}9907 \times 10^{-8}\,\%$** en $k_c(\omega)$.
* **Tres Micrófonos con cavidad ( $L = 20\text{ mm}$, elementos $P_2$, vs. JCA exacto ):** Error relativo de **$1{,}1902 \times 10^{-7}\,\%$** en $Z_c(\omega)$ y **$2{,}2623 \times 10^{-8}\,\%$** en $k_c(\omega)$.
* **Curvas Intrínsecas Fusionadas (ventana sigmoidal en $f_{\text{cross}} = 800\text{ Hz}$, $\Delta f_{\text{blend}} = 100\text{ Hz}$ ):** Error relativo global de **$1{,}49 \times 10^{-7}\,\%$** en $Z_c(\omega)$ y **$1{,}45 \times 10^{-8}\,\%$** en $k_c(\omega)$.
* **Recuperación Inversa en Gemelo Sintético (`L-BFGS-B` en $[0,1]^5$ ):** Recuperación de los cinco descriptores macroestructurales ( $\phi, \sigma_0, \alpha_\infty, \Lambda_v, \Lambda_t$ ) con errores relativos individuales entre **$1{,}54 \times 10^{-6}\,\%$** y **$1{,}37 \times 10^{-5}\,\%$**.

*(Nota metodológica: los resultados anteriores corresponden a una verificación numérica determinista sin ruido sobre espuma Basotect G+. La proyección experimental hacia mezclas asfálticas porosas contempla una estrategia híbrida de doble diámetro de tubo, $D = 100\text{ mm}$ y $D = 50\text{ mm}$, espaciamiento intermicrófono múltiple y cavidades estrictamente positivas $L_1, L_2 > 0$).*

---

## 🏛️ 6. Financiamiento

Este trabajo de título fue desarrollado en el marco del proyecto **Fondecyt Regular N.º 1250496**, financiado por la **Agencia Nacional de Investigación y Desarrollo (ANID)** del Gobierno de Chile, en la Facultad de Ciencias de la Ingeniería de la **Universidad Austral de Chile (UACh)**.
