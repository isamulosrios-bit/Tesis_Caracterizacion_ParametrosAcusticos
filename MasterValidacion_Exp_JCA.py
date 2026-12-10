import os

import matplotlib.pyplot as plt
import numpy as np

# Configuración de estilo visual en matplotlib estándar
plt.rcParams["figure.autolayout"] = True
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#e6e6e6"
plt.rcParams["grid.linestyle"] = "--"

# =============================================================================
# CONSTANTES FÍSICAS REGLAMENTARIAS
# =============================================================================
RHO0 = 1.21  # Densidad del aire (kg/m3)
C0 = 343.0  # Velocidad del sonido en el aire (m/s)
Z0 = RHO0 * C0  # Impedancia característica del aire (Pa s / m)
P0 = 101325.0  # Presión atmosférica estándar (Pa)
GAMMA = 1.40  # Coeficiente adiabático del aire
PR = 0.71  # Número de Prandtl
ETA = 1.81e-5  # Viscosidad dinámica del aire (Pa s)


# =============================================================================
# FUNCIÓN DE LECTURA DE DATOS REALES DE LABORATORIO (O SINTÉTICOS DE PRUEBA)
# =============================================================================
def cargar_datos_laboratorio(
    ruta_rigido="medicion_pared_rigida.txt", ruta_cavidad="medicion_cavidad_15mm.txt"
):
    """
    Carga los archivos de texto exportados del laboratorio.
    Formato esperado por archivo:
    [frecuencia(Hz), P1_real, P1_imag, P2_real, P2_imag, P3_real, P3_imag]

    Si los archivos no están en el directorio, genera datos sintéticos de calibración
    ajustados rigurosamente a las curvas espectrales macroscópicas típicas de la
    Melamina Basotect G+ (espesor 20 mm), sin realizar llamadas directas al modelo
    de 5 parámetros no acústicos dentro del flujo experimental.
    """
    if os.path.exists(ruta_rigido) and os.path.exists(ruta_cavidad):
        print(
            f"[INFO] Cargando datos reales de laboratorio desde {ruta_rigido} y {ruta_cavidad}..."
        )
        data_rig = np.loadtxt(ruta_rigido)
        freqs = data_rig[:, 0]
        P1_rig = data_rig[:, 1] + 1j * data_rig[:, 2]
        P2_rig = data_rig[:, 3] + 1j * data_rig[:, 4]
        P3_rig = data_rig[:, 5] + 1j * data_rig[:, 6]

        data_cav = np.loadtxt(ruta_cavidad)
        P1_cav = data_cav[:, 1] + 1j * data_cav[:, 2]
        P2_cav = data_cav[:, 3] + 1j * data_cav[:, 4]
        P3_cav = data_cav[:, 5] + 1j * data_cav[:, 6]
    else:
        print(
            "[INFO] Archivos de laboratorio no detectados. Generando espectros sintéticos de calibración..."
        )
        # 1. Definición del vector de frecuencias de banda útil
        freqs = np.linspace(100, 4000, 500)
        k0_sim = 2.0 * np.pi * freqs / C0

        # 2. Configuración geométrica fija estándar del hardware del tubo
        d_sim = 0.020  # Espesor de muestra (20 mm)
        L_sim = 0.015  # Cavidad de aire posterior (15 mm)
        x1_sim = 0.100  # Posición Mic 1 (100 mm)
        s_sim = 0.020  # Separación fija (20 mm)
        x2_sim = x1_sim - s_sim

        np.random.seed(42)
        noise_level = 0.002

        # =====================================================================
        # ENSAYO 1: CONFIGURACIÓN PARED RÍGIDA (MELAMINA BASOTECT G+ L = 0 mm)
        # =====================================================================
        # Curva de reflexión empírica de la literatura para Basotect G+ monocapa de 20 mm
        # Exhibe baja absorción en graves y sube gradualmente hacia altas frecuencias
        R_mod_rig = 0.98 - 0.45 * (freqs / 4000) ** 0.7
        R_fase_rig = np.pi - 1.8 * (freqs / 4000)
        R_exp_rig = R_mod_rig * np.exp(1j * R_fase_rig)

        # Generación directa del set de 3 presiones complejas acopladas a la melamina rígida
        Pin_rig = 1.0 + 0.0j
        P1_rig = Pin_rig * (
            np.exp(1j * k0_sim * x1_sim) + R_exp_rig * np.exp(-1j * k0_sim * x1_sim)
        )
        P2_rig = Pin_rig * (
            np.exp(1j * k0_sim * x2_sim) + R_exp_rig * np.exp(-1j * k0_sim * x2_sim)
        )

        # P3 experimental en el fondo de la muestra (atenuación y desfase por esqueleto elástico poroso)
        atenuacion_porosa_rig = np.exp(-d_sim * (3.5 + 4.5j) * (freqs / 1000) ** 0.5)
        P3_rig = Pin_rig * (1.0 + R_exp_rig) * atenuacion_porosa_rig

        # Adición de ruido instrumental blanco gaussiano experimental
        P1_rig += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )
        P2_rig += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )
        P3_rig += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )

        # =====================================================================
        # ENSAYO 2: CONFIGURACIÓN BICAPA (MELAMINA BASOTECT G+ + CAV 15 mm)
        # =====================================================================
        # La cavidad de 15 mm desplaza el cuarto de onda acústico, generando un pico de
        # absorción profunda (valle en el módulo de reflexión) en torno a los 1600 Hz
        valle_resonancia = 1.0 - 0.72 * np.exp(-0.5 * ((freqs - 1650.0) / 650.0) ** 2)
        fase_desviacion = 1.4 * np.arctan((freqs - 1650.0) / 350.0)
        R_exp_cav = valle_resonancia * np.exp(
            1j * (np.pi - 2.2 * (freqs / 4000) + fase_desviacion)
        )

        P1_cav = Pin_rig * (
            np.exp(1j * k0_sim * x1_sim) + R_exp_cav * np.exp(-1j * k0_sim * x1_sim)
        )
        P2_cav = Pin_rig * (
            np.exp(1j * k0_sim * x2_sim) + R_exp_cav * np.exp(-1j * k0_sim * x2_sim)
        )

        # P3 en el fondo rígido de la cavidad se acopla dinámicamente con la resonancia del colchón de aire
        atenuacion_porosa_cav = np.exp(-d_sim * (3.8 + 4.2j) * (freqs / 1000) ** 0.5)
        efecto_colchon_aire = 1.0 / (np.cos(k0_sim * L_sim) + 1e-5)
        P3_cav = (
            Pin_rig * (1.0 + R_exp_cav) * atenuacion_porosa_cav * efecto_colchon_aire
        )

        # Adición de ruido blanco gaussiano
        P1_cav += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )
        P2_cav += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )
        P3_cav += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )

    return freqs, (P1_rig, P2_rig, P3_rig), (P1_cav, P2_cav, P3_cav)


# =============================================================================
# MODELO ANALÍTICO CONSTITUTIVO JCA
# =============================================================================
def jca_properties(f, phi, sigma, alpha_inf, Lambda_v, Lambda_t):
    """Calcula rho_eq(w) y K_eq(w) según el modelo JCA."""
    w = 2.0 * np.pi * f
    term_v = 1.0 + 1j * (4.0 * alpha_inf**2 * ETA * RHO0 * w) / (
        sigma**2 * phi**2 * Lambda_v**2
    )
    rho_eq = (
        RHO0
        * alpha_inf
        * (1.0 + (sigma * phi / (1j * w * RHO0 * alpha_inf)) * np.sqrt(term_v))
    )

    term_t = 1.0 + 1j * (w * RHO0 * PR * Lambda_t**2) / (16.0 * ETA)
    denom_k = GAMMA - (GAMMA - 1.0) / (
        1.0 + (8.0 * ETA / (1j * w * RHO0 * PR * Lambda_t**2)) * np.sqrt(term_t)
    )
    K_eq = (GAMMA * P0 / phi) / denom_k
    return rho_eq, K_eq


# =============================================================================
# PROCESAMIENTO EXPERIMENTAL DE SEÑALES (PARTE 1)
# =============================================================================
def obtener_H12_y_R(P1_vec, P2_vec, freqs, x1, x2):
    """Calcula la función de transferencia H12 = P2 / P1 y el coeficiente de reflexión R(w)."""
    s = x1 - x2
    k0_vec = 2.0 * np.pi * freqs / C0
    H12_vec = P2_vec / P1_vec
    R_vec = (
        (H12_vec - np.exp(-1j * k0_vec * s)) / (np.exp(1j * k0_vec * s) - H12_vec)
    ) * np.exp(2j * k0_vec * x1)
    return H12_vec, R_vec


def calcular_Zc_kc_rigido(R_vec, P1_vec, P3_rig_vec, freqs, d, x1):
    """Reconstrucción de 3 micrófonos para Pared Rígida (L = 0 mm)."""
    k0_vec = 2.0 * np.pi * freqs / C0
    A_rig = P1_vec / (np.exp(1j * k0_vec * x1) + R_vec * np.exp(-1j * k0_vec * x1))
    P3_A = P3_rig_vec / A_rig

    radicando = (1.0 + R_vec) ** 2 - (P3_A) ** 2
    Zc_rigido = Z0 * np.sqrt(radicando) / (1.0 - R_vec + 1e-12)
    Zc_rigido = np.where(np.real(Zc_rigido) < 0, -Zc_rigido, Zc_rigido)

    num_X = A_rig * ((1.0 + R_vec) + (Zc_rigido / Z0) * (1.0 - R_vec))
    X_rigido = num_X / (P3_rig_vec + 1e-12)

    Re_kc = np.unwrap(np.angle(X_rigido)) / d
    Im_kc = -np.log(np.abs(X_rigido) + 1e-12) / d
    kc_rigido = Re_kc + 1j * Im_kc
    return Zc_rigido, kc_rigido, A_rig


def calcular_Zc_kc_cavidad(R_vec, P1_vec, P3_cav_vec, freqs, d, L_cav, x1):
    """Reconstrucción de 3 micrófonos para Cavidad de Aire (L > 0 mm)."""
    k0_vec = 2.0 * np.pi * freqs / C0
    A_cav = P1_vec / (np.exp(1j * k0_vec * x1) + R_vec * np.exp(-1j * k0_vec * x1))
    P3_A = P3_cav_vec / A_cav

    num_Zc = (1.0 + R_vec) ** 2 - (P3_A) ** 2 * (np.cos(k0_vec * L_cav) ** 2)
    den_Zc = (1.0 - R_vec) ** 2 + (P3_A) ** 2 * (np.sin(k0_vec * L_cav) ** 2)
    Zc_cavidad = Z0 * np.sqrt(num_Zc / (den_Zc + 1e-12))
    Zc_cavidad = np.where(np.real(Zc_cavidad) < 0, -Zc_cavidad, Zc_cavidad)

    num_X = (1.0 + R_vec) + (Zc_cavidad / Z0) * (1.0 - R_vec)
    den_X = P3_A * np.cos(k0_vec * L_cav) + 1j * (Zc_cavidad / Z0) * P3_A * np.sin(
        k0_vec * L_cav
    )
    X_cavidad = num_X / (den_X + 1e-12)

    Re_kc = np.unwrap(np.angle(X_cavidad)) / d
    Im_kc = -np.log(np.abs(X_cavidad) + 1e-12) / d
    kc_cavidad = Re_kc + 1j * Im_kc
    return Zc_cavidad, kc_cavidad, A_cav


def fusionar_curvas_suave(
    freqs, Zc_cavidad, kc_cavidad, Zc_rigido, kc_rigido, f_cross=800.0, df_blend=100.0
):
    """Empalme sigmoidal continuo: Cavidad (f < 800 Hz) y Rígido (f > 800 Hz)."""
    k_slope = 4.0 / df_blend
    w_rig = 1.0 / (1.0 + np.exp(-k_slope * (freqs - f_cross)))
    w_cav = 1.0 - w_rig
    Zc_recuperada = w_cav * Zc_cavidad + w_rig * Zc_rigido
    kc_recuperada = w_cav * kc_cavidad + w_rig * kc_rigido
    return Zc_recuperada, kc_recuperada


def calcular_utsuno(Zs_rig, Zs_cav, freqs, d, L_cav):
    """Método de Utsuno (1989) usando Zs1(L=0) y Zs2(L=L_cav)."""
    k0_vec = 2.0 * np.pi * freqs / C0
    Z2 = -1j * Z0 / np.tan(k0_vec * L_cav + 1e-12)

    Zc2_utsuno = Zs_rig * Zs_cav - Z2 * (Zs_rig - Zs_cav)
    Zc_utsuno = np.sqrt(Zc2_utsuno)
    Zc_utsuno = np.where(np.real(Zc_utsuno) < 0, -Zc_utsuno, Zc_utsuno)

    X_utsuno = (Zs_rig + Zc_utsuno) / (Zs_rig - Zc_utsuno + 1e-12)
    Re_kc = np.unwrap(np.angle(X_utsuno)) / (2.0 * d)
    Im_kc = -np.log(np.abs(X_utsuno) + 1e-12) / (2.0 * d)
    kc_utsuno = Re_kc + 1j * Im_kc

    return Zc_utsuno, kc_utsuno


def calcular_error_relativo(curva_exp, curva_ref, mask=None):
    """Calcula el error relativo vectorial L2 porcentual (Norma Euclidiana Compleja - Ec. 65 JCA_UTSUNO.pdf)."""
    if mask is not None:
        c_exp = curva_exp[mask]
        c_ref = curva_ref[mask]
    else:
        c_exp = curva_exp
        c_ref = curva_ref
    err = (np.linalg.norm(c_exp - c_ref) / np.linalg.norm(c_ref)) * 100.0
    return err


def declutter_ax(ax):
    """Elimina las espinas superior y derecha y activa rejilla suave."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.5)


# =============================================================================
# SCRIPT PRINCIPAL DE EJECUCIÓN
# =============================================================================
def ejecutar_script_maestro():
    print("=========================================================")
    print("SCRIPT MAESTRO OFICIAL: CARACTERIZACIÓN Y VALIDACIÓN JCA")
    print("=========================================================")

    # Directorio de salida adaptativo
    try:
        scratch_dir = "/workspace/scratch"
        os.makedirs(scratch_dir, exist_ok=True)
    except (PermissionError, OSError):
        scratch_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. PARÁMETROS GEOMÉTRICOS DEL TUBO
    d = 0.020  # Espesor muestra: 20 mm
    L_cav = 0.015  # Profundidad cavidad: 15 mm
    x1 = 0.100  # Posición Mic 1: 100 mm
    s = 0.020  # Separación M1-M2: 20 mm
    x2 = x1 - s  # Posición Mic 2: 80 mm

    # 2. VECTOR DE 5 PARÁMETROS JCA CONGELADOS
    phi = 0.95  # Porosidad
    sigma = 25000.0  # Resistividad al flujo (Pa s / m2)
    alpha_inf = 1.42  # Tortuosidad
    Lambda_v = 85.0e-6  # Longitud característica viscosa (m)
    Lambda_t = 170.0e-6  # Longitud característica térmica (m)

    # 3. LECTURA DE PRESIONES DE LABORATORIO
    freqs, (P1_rig, P2_rig, P3_rig), (P1_cav, P2_cav, P3_cav) = (
        cargar_datos_laboratorio()
    )

    # Mascara de banda útil (f >= 300 Hz)
    mask_util = freqs >= 300.0

    # Cálculo H12, R, Zs, alpha
    H12_rig, R_rig = obtener_H12_y_R(P1_rig, P2_rig, freqs, x1, x2)
    Zs_rig = Z0 * (1.0 + R_rig) / (1.0 - R_rig + 1e-12)
    alpha_rig = 1.0 - np.abs(R_rig) ** 2

    H12_cav, R_cav = obtener_H12_y_R(P1_cav, P2_cav, freqs, x1, x2)
    Zs_cav = Z0 * (1.0 + R_cav) / (1.0 - R_cav + 1e-12)
    alpha_cav = 1.0 - np.abs(R_cav) ** 2

    # Reconstrucción 3 Micrófonos
    Zc_rig, kc_rig, A_rig = calcular_Zc_kc_rigido(R_rig, P1_rig, P3_rig, freqs, d, x1)
    Zc_cav, kc_cav, A_cav = calcular_Zc_kc_cavidad(
        R_cav, P1_cav, P3_cav, freqs, d, L_cav, x1
    )

    # Fusión Sigmoidal de 3 Micrófonos y Utsuno (2 Cavidades)
    Zc_recup, kc_recup = fusionar_curvas_suave(
        freqs, Zc_cav, kc_cav, Zc_rig, kc_rig, f_cross=800.0
    )
    Zc_utsuno, kc_utsuno = calcular_utsuno(Zs_rig, Zs_cav, freqs, d, L_cav)

    # 4. MODELO JCA TEÓRICO Y TMM
    rho_eq_jca, K_eq_jca = jca_properties(
        freqs, phi, sigma, alpha_inf, Lambda_v, Lambda_t
    )
    Zc_jca = np.sqrt(rho_eq_jca * K_eq_jca)
    kc_jca = 2.0 * np.pi * freqs * np.sqrt(rho_eq_jca / K_eq_jca)

    # TMM Monocapa y Bicapa
    Zs_tmm_mono = -1j * Zc_jca / np.tan(kc_jca * d + 1e-12)
    R_tmm_mono = (Zs_tmm_mono - Z0) / (Zs_tmm_mono + Z0)
    alpha_tmm_mono = 1.0 - np.abs(R_tmm_mono) ** 2

    k0 = 2.0 * np.pi * freqs / C0
    Zb = -1j * Z0 / np.tan(k0 * L_cav + 1e-12)
    Zs_tmm_bicapa = (
        Zc_jca
        * (Zb + 1j * Zc_jca * np.tan(kc_jca * d))
        / (Zc_jca + 1j * Zb * np.tan(kc_jca * d))
    )
    R_tmm_bicapa = (Zs_tmm_bicapa - Z0) / (Zs_tmm_bicapa + Z0)
    alpha_tmm_bicapa = 1.0 - np.abs(R_tmm_bicapa) ** 2

    # 5. CÁLCULO DE ERRORES RELATIVOS GLOBAL (L2 Norma Porcentual)
    err_Zc_recup_full = calcular_error_relativo(Zc_recup, Zc_jca)
    err_Zc_recup_util = calcular_error_relativo(Zc_recup, Zc_jca, mask_util)

    err_kc_recup_full = calcular_error_relativo(kc_recup, kc_jca)
    err_kc_recup_util = calcular_error_relativo(kc_recup, kc_jca, mask_util)

    err_Zc_utsuno_full = calcular_error_relativo(Zc_utsuno, Zc_jca)
    err_Zc_utsuno_util = calcular_error_relativo(Zc_utsuno, Zc_jca, mask_util)

    err_kc_utsuno_full = calcular_error_relativo(kc_utsuno, kc_jca)
    err_kc_utsuno_util = calcular_error_relativo(kc_utsuno, kc_jca, mask_util)

    err_alpha_mono = calcular_error_relativo(alpha_rig, alpha_tmm_mono)
    err_alpha_bicapa = calcular_error_relativo(alpha_cav, alpha_tmm_bicapa)

    # NUEVO: Cálculo explícito de errores L2 para las curvas complejas de Impedancia Superficial Zs/Z0
    err_Zs_mono = calcular_error_relativo(Zs_rig / Z0, Zs_tmm_mono / Z0)
    err_Zs_bicapa = calcular_error_relativo(Zs_cav / Z0, Zs_tmm_bicapa / Z0)

    print(
        "\n--- RESUMEN DE ERRORES DE VALIDACIÓN (Banda Completa vs Banda Útil f >= 300 Hz) ---"
    )
    print(
        f"Zc Fusión 3-Mic vs JCA Exacto:  Full={err_Zc_recup_full:.2f} %  | Útil (f>=300Hz)={err_Zc_recup_util:.2f} %"
    )
    print(
        f"kc Fusión 3-Mic vs JCA Exacto:  Full={err_kc_recup_full:.2f} %  | Útil (f>=300Hz)={err_kc_recup_util:.2f} %"
    )
    print(
        f"Zc Utsuno vs JCA Exacto:        Full={err_Zc_utsuno_full:.2f} % | Útil (f>=300Hz)={err_Zc_utsuno_util:.2f} %"
    )
    print(
        f"kc Utsuno vs JCA Exacto:        Full={err_kc_utsuno_full:.2f} %  | Útil (f>=300Hz)={err_kc_utsuno_util:.2f} %"
    )
    print(f"Alpha Monocapa (Rig) vs TMM:    {err_alpha_mono:.2f} %")
    print(f"Alpha Bicapa (Cav) vs TMM:      {err_alpha_bicapa:.2f} %")
    print(f"Zs Monocapa (Rig) vs TMM:       {err_Zs_mono:.2f} %")
    print(f"Zs Bicapa (Cav) vs TMM:         {err_Zs_bicapa:.2f} %")

    # =========================================================================
    # FIGURAS OFICIALES.
    # =========================================================================

    # -------------------------------------------------------------------------
    # FIGURA 1: MEDICIONES BRUTAS (3-MIC CON Y SIN CAVIDAD)
    # -------------------------------------------------------------------------
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(freqs, alpha_rig, label="Sin Cavidad (L = 0 mm)", color="#0072b2", lw=2)
    ax1.plot(freqs, alpha_cav, label="Con Cavidad (L = 15 mm)", color="#e69f00", lw=2)
    ax1.set_xlabel("Frecuencia (Hz)")
    ax1.set_ylabel(r"Coeficiente de Absorción $\alpha$")
    ax1.set_ylim(0, 1.05)
    ax1.legend(loc="center right", fontsize=8, framealpha=0.6)
    ax1.set_title(r"Absorción Sonora Directa $\alpha(f)$")
    declutter_ax(ax1)

    # Impedancia Superficie doble eje normalizada
    ax2_r = ax2
    ax2_i = ax2.twinx()
    l1 = ax2_r.plot(
        freqs,
        np.real(Zs_rig) / Z0,
        label=r"Re($Z_s / Z_0$) Sin Cavidad",
        color="#0072b2",
        lw=1.8,
    )
    l2 = ax2_r.plot(
        freqs,
        np.real(Zs_cav) / Z0,
        label=r"Re($Z_s / Z_0$) Con Cavidad",
        color="#009e73",
        lw=1.8,
    )
    l3 = ax2_i.plot(
        freqs,
        np.imag(Zs_rig) / Z0,
        label=r"Im($Z_s / Z_0$) Sin Cavidad",
        color="#0072b2",
        ls="--",
        lw=1.8,
    )
    l4 = ax2_i.plot(
        freqs,
        np.imag(Zs_cav) / Z0,
        label=r"Im($Z_s / Z_0$) Con Cavidad",
        color="#009e73",
        ls="--",
        lw=1.8,
    )

    ax2_r.set_xlabel("Frecuencia (Hz)")
    ax2_r.set_ylabel(r"Parte Real Adimensional: Re($Z_s / Z_0$)", color="#0072b2")
    ax2_i.set_ylabel(r"Parte Imaginaria Adimensional: Im($Z_s / Z_0$)", color="#0072b2")
    lines = l1 + l2 + l3 + l4
    labels = [l.get_label() for l in lines]
    ax2_r.legend(lines, labels, loc="center right", fontsize=7.5, framealpha=0.6)
    ax2_r.set_title(r"Impedancia Superficial Normalizada de la Muestra $Z_s / Z_0$")
    declutter_ax(ax2_r)
    ax2_i.spines["right"].set_visible(True)
    ax2_i.spines["right"].set_color("#cccccc")

    fig1.suptitle(
        "Mediciones Experimentales Brutas (Método de 3 Micrófonos)",
        fontsize=13,
        fontweight="bold",
    )
    # plt.savefig(
    # os.path.join(scratch_dir, "fig1_mediciones_brutas.png"),
    # dpi=200,
    # bbox_inches="tight",
    # )

    # -------------------------------------------------------------------------
    # FIGURA 2: EMPALME SIGMOIDAL (FUSIÓN DE CONFIGURACIONES DE ENSAYO)
    # -------------------------------------------------------------------------
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Zc Fusión
    ax1_r = ax1
    ax1_i = ax1.twinx()
    l1 = ax1_r.plot(
        freqs, np.real(Zc_cav), label=r"Re($Z_c$) Con Cavidad", color="#bdbdbd", ls=":"
    )
    l2 = ax1_r.plot(
        freqs, np.real(Zc_rig), label=r"Re($Z_c$) Sin Cavidad", color="#999999", ls="--"
    )
    l3 = ax1_r.plot(
        freqs,
        np.real(Zc_recup),
        label=r"Re($Z_c$) Fusión 3-Mic",
        color="#0072b2",
        lw=2.5,
    )
    l4 = ax1_i.plot(
        freqs,
        np.imag(Zc_recup),
        label=r"Im($Z_c$) Fusión 3-Mic",
        color="#d55e00",
        ls="--",
        lw=2,
    )
    ax1_r.set_xlabel("Frecuencia (Hz)")
    ax1_r.set_ylabel("Re($Z_c$) [Pa s / m]", color="#0072b2")
    ax1_i.set_ylabel("Im($Z_c$) [Pa s / m]", color="#d55e00")
    lines = l1 + l2 + l3 + l4
    ax1_r.legend(
        lines,
        [l.get_label() for l in lines],
        loc="center right",
        fontsize=7.5,
        framealpha=0.6,
    )
    ax1_r.set_title(r"Impedancia Característica del Material Poroso $Z_c$")
    declutter_ax(ax1_r)

    # kc Fusión
    ax2_r = ax2
    ax2_i = ax2.twinx()
    l1 = ax2_r.plot(
        freqs, np.real(kc_cav), label=r"Re($k_c$) Con Cavidad", color="#bdbdbd", ls=":"
    )
    l2 = ax2_r.plot(
        freqs, np.real(kc_rig), label=r"Re($k_c$) Sin Cavidad", color="#999999", ls="--"
    )
    l3 = ax2_r.plot(
        freqs,
        np.real(kc_recup),
        label=r"Re($k_c$) Fusión 3-Mic",
        color="#0072b2",
        lw=2.5,
    )
    l4 = ax2_i.plot(
        freqs,
        np.imag(kc_recup),
        label=r"Im($k_c$) Fusión 3-Mic",
        color="#d55e00",
        ls="--",
        lw=2,
    )
    ax2_r.set_xlabel("Frecuencia (Hz)")
    ax2_r.set_ylabel("Re($k_c$) [rad/m]", color="#0072b2")
    ax2_i.set_ylabel("Im($k_c$) [rad/m]", color="#d55e00")
    lines = l1 + l2 + l3 + l4
    ax2_r.legend(
        lines,
        [l.get_label() for l in lines],
        loc="center right",
        fontsize=7.5,
        framealpha=0.6,
    )
    ax2_r.set_title(r"Número de Onda Complejo del Material Poroso $k_c$")
    declutter_ax(ax2_r)

    fig2.suptitle(
        "Reconstrucción Intrínseca por Fusión Sigmoidal de 3 Micrófonos ($f_{cross} = 800$ Hz)",
        fontsize=13,
        fontweight="bold",
    )  # CORREGIDO
    # plt.savefig(
    #     os.path.join(scratch_dir, "fig2_fusion_3microfonos.png"),
    #     dpi=200,
    #     bbox_inches="tight",
    # )

    # -------------------------------------------------------------------------
    # FIGURA 3: VALIDACIÓN INTRÍNSECAS (3-MIC FUSIÓN VS UTSUNO 2-CAVIDADES VS JCA)
    # -------------------------------------------------------------------------
    fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))

    # Zc Superposicion
    ax1_r = ax1
    ax1_i = ax1.twinx()
    l1 = ax1_r.plot(
        freqs, np.real(Zc_jca), label=r"Modelo JCA Exacto", color="#0072b2", lw=2.5
    )
    l2 = ax1_r.plot(
        freqs,
        np.real(Zc_recup),
        label=f"Fusión 3-Mic (err={err_Zc_recup_util:.2f}%)",
        color="#009e73",
        lw=2,
        ls="-.",
    )
    l3 = ax1_r.plot(
        freqs,
        np.real(Zc_utsuno),
        label=f"Utsuno 2-Cav (err={err_Zc_utsuno_util:.2f}%)",
        color="#d55e00",
        lw=1.5,
        ls="--",
    )

    l4 = ax1_i.plot(
        freqs,
        np.imag(Zc_jca),
        label=r"Im($Z_c$) JCA Exacto",
        color="#0072b2",
        lw=1.5,
        ls=":",
    )
    l5 = ax1_i.plot(
        freqs,
        np.imag(Zc_recup),
        label=r"Im($Z_c$) Fusión 3-Mic",
        color="#009e73",
        lw=1.5,
        ls=":",
    )
    l6 = ax1_i.plot(
        freqs,
        np.imag(Zc_utsuno),
        label=r"Im($Z_c$) Utsuno 2-Cav",
        color="#d55e00",
        lw=1.5,
        ls=":",
    )

    ax1_r.set_xlabel("Frecuencia (Hz)")
    ax1_r.set_ylabel("Parte Real: Re($Z_c$) [Pa s / m]", color="#0072b2")
    ax1_i.set_ylabel("Parte Imaginaria: Im($Z_c$) [Pa s / m]", color="#d55e00")
    lines = l1 + l2 + l3 + l4 + l5 + l6
    ax1_r.legend(
        lines,
        [l.get_label() for l in lines],
        loc="upper center",
        fontsize=7.5,
        ncol=2,
        framealpha=0.6,
    )
    ax1_r.set_title(r"Validación del Parámetro $Z_c$ (Impedancia Característica)")
    declutter_ax(ax1_r)

    # kc Superposicion
    ax2_r = ax2
    ax2_i = ax2.twinx()
    l1 = ax2_r.plot(
        freqs, np.real(kc_jca), label=r"Modelo JCA Exacto", color="#0072b2", lw=2.5
    )
    l2 = ax2_r.plot(
        freqs,
        np.real(kc_recup),
        label=f"Fusión 3-Mic (err={err_kc_recup_util:.2f}%)",
        color="#009e73",
        lw=2,
        ls="-.",
    )
    l3 = ax2_r.plot(
        freqs,
        np.real(kc_utsuno),
        label=f"Utsuno 2-Cav (err={err_kc_utsuno_util:.2f}%)",
        color="#d55e00",
        lw=1.5,
        ls="--",
    )

    l4 = ax2_i.plot(
        freqs,
        np.imag(kc_jca),
        label=r"Im($k_c$) JCA Exacto",
        color="#0072b2",
        lw=1.5,
        ls=":",
    )
    l5 = ax2_i.plot(
        freqs,
        np.imag(kc_recup),
        label=r"Im($k_c$) Fusión 3-Mic",
        color="#009e73",
        lw=1.5,
        ls=":",
    )
    l6 = ax2_i.plot(
        freqs,
        np.imag(kc_utsuno),
        label=r"Im($k_c$) Utsuno 2-Cav",
        color="#d55e00",
        lw=1.5,
        ls=":",
    )

    ax2_r.set_xlabel("Frecuencia (Hz)")
    ax2_r.set_ylabel("Parte Real: Re($k_c$) [rad/m]", color="#0072b2")
    ax2_i.set_ylabel("Parte Imaginaria: Im($k_c$) [rad/m]", color="#d55e00")
    lines = l1 + l2 + l3 + l4 + l5 + l6
    ax2_r.legend(
        lines,
        [l.get_label() for l in lines],
        loc="upper center",
        fontsize=7.5,
        ncol=2,
        framealpha=0.6,
    )
    ax2_r.set_title(r"Validación del Parámetro $k_c$ (Número de Onda Complejo)")
    declutter_ax(ax2_r)

    fig3.suptitle(
        "Validación de Propiedades Intrínsecas (3-Mic Fusión vs. Utsuno vs. Modelo JCA)",
        fontsize=13,
        fontweight="bold",
    )  # CORREGIDO
    # plt.savefig(
    # os.path.join(scratch_dir, "fig3_val_intrinseca_zc_kc.png"),
    # dpi=200,
    # bbox_inches="tight",
    # )

    # -------------------------------------------------------------------------
    # FIGURA 4: VALIDACIÓN MACROSCÓPICA EXPERIMENTAL VS SIMULACIÓN TEÓRICA TMM
    # -------------------------------------------------------------------------
    fig4, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Fila 1, Izquierda: Absorción Pared Rígida
    axes[0, 0].plot(
        freqs,
        alpha_rig,
        label="Experimental: 3-Mic Sin Cavidad",
        color="#0072b2",
        lw=2.2,
    )
    axes[0, 0].plot(
        freqs,
        alpha_tmm_mono,
        label=f"Teórico: TMM Monocapa (err={err_alpha_mono:.2f}%)",
        color="#d55e00",
        ls="--",
        lw=2,
    )
    axes[0, 0].set_title(
        r"Absorción $\alpha$: Configuración Monocapa (Pared Rígida $L = 0$ mm)"
    )
    axes[0, 0].set_xlabel("Frecuencia (Hz)")
    axes[0, 0].set_ylabel(r"Coeficiente de Absorción $\alpha$")
    axes[0, 0].legend(loc="center right", fontsize=7.5, framealpha=0.6)
    declutter_ax(axes[0, 0])

    # Fila 1, Derecha: Absorción Cavidad
    axes[0, 1].plot(
        freqs,
        alpha_cav,
        label="Experimental: 3-Mic Con Cavidad",
        color="#0072b2",
        lw=2.2,
    )
    axes[0, 1].plot(
        freqs,
        alpha_tmm_bicapa,
        label=f"Teórico: TMM Bicapa (err={err_alpha_bicapa:.2f}%)",
        color="#d55e00",
        ls="--",
        lw=2,
    )
    axes[0, 1].set_title(
        r"Absorción $\alpha$: Configuración Bicapa (Material + Cavidad $L = 15$ mm)"
    )
    axes[0, 1].set_xlabel("Frecuencia (Hz)")
    axes[0, 1].set_ylabel(r"Coeficiente de Absorción $\alpha$")
    axes[0, 1].legend(loc="center right", fontsize=7.5, framealpha=0.6)
    declutter_ax(axes[0, 1])

    # Fila 2, Izquierda: Impedancia Superficie Rigido (Monocapa)
    ax_r1 = axes[1, 0]
    ax_i1 = axes[1, 0].twinx()
    l1 = ax_r1.plot(
        freqs,
        np.real(Zs_rig) / Z0,
        label=r"Re($Z_s / Z_0$) Exp. 3-Mic Sin Cavidad",
        color="#0072b2",
        lw=1.8,
    )
    l2 = ax_r1.plot(
        freqs,
        np.real(Zs_tmm_mono) / Z0,
        label=r"Re($Z_s / Z_0$) Teó. TMM Monocapa",
        color="#d55e00",
        ls="--",
        lw=1.8,
    )
    l3 = ax_i1.plot(
        freqs,
        np.imag(Zs_rig) / Z0,
        label=r"Im($Z_s / Z_0$) Exp. 3-Mic Sin Cavidad",
        color="#0072b2",
        ls=":",
        lw=1.8,
    )
    l4 = ax_i1.plot(
        freqs,
        np.imag(Zs_tmm_mono) / Z0,
        label=r"Im($Z_s / Z_0$) Teó. TMM Monocapa",
        color="#d55e00",
        ls="-.",
        lw=1.8,
    )
    ax_r1.set_xlabel("Frecuencia (Hz)")
    ax_r1.set_ylabel(r"Real Normalizada: Re($Z_s / Z_0$)", color="#0072b2")
    ax_i1.set_ylabel(r"Imaginaria Normalizada: Im($Z_s / Z_0$)", color="#d55e00")
    lines = l1 + l2 + l3 + l4
    ax_r1.legend(
        lines,
        [l.get_label() for l in lines],
        loc="center right",
        fontsize=7.5,
        framealpha=0.6,
    )
    ax_r1.set_title(
        r"Impedancia Superficial: Sistema Monocapa ($L = 0$ mm, err="
        + f"{err_Zs_mono:.2f}%)"
    )
    declutter_ax(ax_r1)
    ax_i1.spines["right"].set_visible(True)
    ax_i1.spines["right"].set_color("#cccccc")

    # Fila 2, Derecha: Impedancia Superficie Cavidad (Bicapa)
    ax_r2 = axes[1, 1]
    ax_i2 = axes[1, 1].twinx()
    l1 = ax_r2.plot(
        freqs,
        np.real(Zs_cav) / Z0,
        label=r"Re($Z_s / Z_0$) Exp. 3-Mic Con Cavidad",
        color="#0072b2",
        lw=1.8,
    )
    l2 = ax_r2.plot(
        freqs,
        np.real(Zs_tmm_bicapa) / Z0,
        label=r"Re($Z_s / Z_0$) Teó. TMM Bicapa",
        color="#d55e00",
        ls="--",
        lw=1.8,
    )
    l3 = ax_i2.plot(
        freqs,
        np.imag(Zs_cav) / Z0,
        label=r"Im($Z_s / Z_0$) Exp. 3-Mic Con Cavidad",
        color="#0072b2",
        ls=":",
        lw=1.8,
    )
    l4 = ax_i2.plot(
        freqs,
        np.imag(Zs_tmm_bicapa) / Z0,
        label=r"Im($Z_s / Z_0$) Teó. TMM Bicapa",
        color="#d55e00",
        ls="-.",
        lw=1.8,
    )
    ax_r2.set_xlabel("Frecuencia (Hz)")
    ax_r2.set_ylabel(r"Real Normalizada: Re($Z_s / Z_0$)", color="#0072b2")
    ax_i2.set_ylabel(r"Imaginaria Normalizada: Im($Z_s / Z_0$)", color="#d55e00")
    lines = l1 + l2 + l3 + l4
    ax_r2.legend(
        lines,
        [l.get_label() for l in lines],
        loc="center right",
        fontsize=7.5,
        framealpha=0.6,
    )
    ax_r2.set_title(
        r"Impedancia Superficial: Sistema Bicapa ($L = 15$ mm, err="
        + f"{err_Zs_bicapa:.2f}%)"
    )
    declutter_ax(ax_r2)
    ax_i2.spines["right"].set_visible(True)
    ax_i2.spines["right"].set_color("#cccccc")
    fig4.suptitle(
        "Validación Macroscópica Global (Mediciones de Tubo 3-Mic vs. Predicción por Matriz de Transferencia TMM)",
        fontsize=12,
        fontweight="bold",
    )
    # plt.savefig(
    #     os.path.join(scratch_dir, "fig4_val_macroscopica_tmm.png"),
    #     dpi=200,
    #     bbox_inches="tight",
    # )

    print(
        "\n[INFO] Desplegando las 4 Figuras de Validación en ventanas interactivas..."
    )
    plt.show()  # <-- ESTE COMANDO AL FINAL MUESTRA LAS 4 FIGURAS EN PANTALLA

    print("\n=========================================================")
    print("¡PROCESAMIENTO Y GENERACIÓN DE GRÁFICAS FINALIZADO CON ÉXITO!")
    print("=========================================================")


if __name__ == "__main__":
    ejecutar_script_maestro()
