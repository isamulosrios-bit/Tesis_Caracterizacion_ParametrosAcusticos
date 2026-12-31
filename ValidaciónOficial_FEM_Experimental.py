import os

import matplotlib.pyplot as plt
import numpy as np

# Configuración básica de estilo visual en matplotlib
plt.rcParams["figure.autolayout"] = True
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#e6e6e6"
plt.rcParams["grid.linestyle"] = "--"

# =============================================================================
# CONSTANTES FÍSICAS UNIVERSALES DEL AIRE
# =============================================================================
RHO0 = 1.225  # Densidad del aire (kg/m3)
C0 = 343.0  # Velocidad del sonido en el aire (m/s)
Z0 = RHO0 * C0  # Impedancia característica del aire (Pa s / m)
P0 = 101325.0  # Presión atmosférica estática (Pa)
GAMMA = 1.40  # Coeficiente de expansión adiabática
PR = 0.71  # Número de Prandtl
ETA = 1.81e-5  # Viscosidad dinámica del aire (Pa s)

# =============================================================================
# BLOQUE 1: MODELO TEÓRICO JCA Y PARÁMETROS NO ACÚSTICOS DE ENTRADA
# =============================================================================
params_entrada = {
    "phi": 0.9838,  # Porosidad
    "sigma": 12200.0,  # Resistividad estática al flujo (N s / m^4)
    "alpha_inf": 1.06,  # Tortuosidad
    "Lambda_v": 91e-6,  # Longitud característica viscosa (m)
    "Lambda_t": 190e-6,  # Longitud característica térmica (m)
}


def jca_properties(f, phi, sigma, alpha_inf, Lambda_v, Lambda_t):
    """Calcula la densidad equivalente rho_eq(w) y compresibilidad K_eq(w) del modelo JCA."""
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
# BLOQUE 2 MODIFICADO: FORMULACIÓN FEM REALISTA
# =============================================================================
import matplotlib.pyplot as plt
import ufl
from dolfinx import fem, geometry, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from petsc4py import PETSc


def get_function_space(domain, elem_tuple):
    if hasattr(fem, "functionspace"):
        return fem.functionspace(domain, elem_tuple)
    else:
        return fem.FunctionSpace(domain, elem_tuple)


class Tubo3MicrofonosFEM:
    def __init__(self, d, L_cav, x1, x2, L_tubo=0.12, h=2.5e-4, degree=2):
        self.d = d
        self.L_cav = L_cav
        self.x1, self.x2 = x1, x2
        self.L_tubo = L_tubo

        # Dominio 1D: [-L_tubo, d + L_cav]
        x_min, x_max = -L_tubo, d + L_cav
        N = int(round((x_max - x_min) / h))
        self.msh = mesh.create_interval(MPI.COMM_SELF, N, [x_min, x_max])

        xs_coords = self.msh.geometry.x[:, 0]
        V0 = get_function_space(self.msh, ("DG", 0))
        xc_cells = V0.tabulate_dof_coordinates()[:, 0]

        # Máscara para la región porosa [0, d]
        self.mask_poroso = (xc_cells > 0.0) & (xc_cells < d)

        self.rho_f = fem.Function(V0)
        self.K_f = fem.Function(V0)

        V = get_function_space(self.msh, ("Lagrange", degree))
        P, q = ufl.TrialFunction(V), ufl.TestFunction(V)

        fdim = self.msh.topology.dim - 1
        izq = np.flatnonzero(np.isclose(xs_coords, x_min)).astype(np.int32)
        der = np.flatnonzero(np.isclose(xs_coords, x_max)).astype(np.int32)

        idx = np.hstack([izq, der]).astype(np.int32)
        val = np.hstack([np.full_like(izq, 1), np.full_like(der, 2)]).astype(np.int32)
        order = np.argsort(idx)

        ft = mesh.meshtags(self.msh, fdim, idx[order], val[order])
        ds = ufl.Measure("ds", domain=self.msh, subdomain_data=ft)
        dx = ufl.Measure("dx", domain=self.msh)

        S = PETSc.ScalarType
        self.c_w2 = fem.Constant(self.msh, S(0))
        self.c_rad = fem.Constant(self.msh, S(0))
        self.c_src = fem.Constant(self.msh, S(0))

        # Formulación débil libre en x_max (Pared rígida natural en el fondo)
        a = (
            (1.0 / self.rho_f) * ufl.inner(ufl.grad(P), ufl.grad(q)) * dx
            - (self.c_w2 / self.K_f) * ufl.inner(P, q) * dx
            + self.c_rad * ufl.inner(P, q) * ds(1)
        )
        # La fuente inyecta energía al sistema usando una amplitud unitaria pura S(1.0)
        Lf = self.c_src * ufl.inner(S(1.0), q) * ds(1)

        opts = {"ksp_type": "preonly", "pc_type": "lu"}
        prefix_str = f"tubo3mic_{int(L_cav * 1000)}mm_"
        try:
            self.problem = LinearProblem(
                a,
                Lf,
                bcs=[],
                petsc_options=opts,
                petsc_options_prefix=prefix_str,
            )
        except TypeError:
            self.problem = LinearProblem(a, Lf, bcs=[], petsc_options=opts)

        # Ubicación de los 3 micrófonos: M1(-x1), M2(-x2), M3(Fondo: d + L_cav)
        pos_p3 = d + L_cav
        self.pts = np.array(
            [[-x1, 0.0, 0.0], [-x2, 0.0, 0.0], [pos_p3, 0.0, 0.0]],
            dtype=np.float64,
        )

        self.pts_search = self.pts.copy()
        self.pts_search[:, 0] = np.clip(
            self.pts_search[:, 0], x_min + 1e-7, x_max - 1e-7
        )

        tree = geometry.bb_tree(self.msh, self.msh.topology.dim)
        cand = geometry.compute_collisions_points(tree, self.pts_search)
        coll = geometry.compute_colliding_cells(self.msh, cand, self.pts_search)

        cells_list = []
        for i in range(3):
            links = coll.links(i)
            if len(links) > 0:
                cells_list.append(links[0])
            else:
                dist = np.abs(xc_cells - self.pts_search[i, 0])
                cells_list.append(np.argmin(dist))
        self.cells = np.array(cells_list, dtype=np.int32)

    def resolver_presiones(self, f, params_jca):
        w = 2.0 * np.pi * f
        k0 = w / C0
        rho_eq, K_eq = jca_properties(f, **params_jca)

        self.rho_f.x.array[:] = np.where(self.mask_poroso, rho_eq, RHO0)
        self.K_f.x.array[:] = np.where(self.mask_poroso, K_eq, RHO0 * C0**2)

        self.c_w2.value = w**2
        self.c_rad.value = 1j * k0 / RHO0
        self.c_src.value = 2.0j * k0 / RHO0

        uh = self.problem.solve()
        presiones = uh.eval(self.pts_search, self.cells).reshape(-1)
        return presiones[0], presiones[1], presiones[2]


# =============================================================================
# BLOQUE 3: PROCESAMIENTO EXPERIMENTAL DE SEÑALES (H12 y R)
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


# =============================================================================
# BLOQUE 4: FÓRMULAS EXPLÍCITAS (Pared Rígida y Cavidad)
# =============================================================================
def calcular_Zc_kc_rigido(R_vec, P1_vec, P3_rig_vec, freqs, d, x1):
    """
    Extrae propiedades intrínsecas y variables macroscópicas completas
    (Zs, Re_Zs, Im_Zs, R, alpha) para la condición Pared Rígida (L = 0 mm).
    """
    k0_vec = 2.0 * np.pi * freqs / C0
    Pin_dinamico = P1_vec / (
        np.exp(1j * k0_vec * x1) + R_vec * np.exp(-1j * k0_vec * x1)
    )
    P3_A = P3_rig_vec / Pin_dinamico

    # Macroscópicos
    R_3microf = R_vec
    Zs_rig = Z0 * (1.0 + R_vec) / (1.0 - R_vec + 1e-12)
    Re_Zs = np.real(Zs_rig)
    Im_Zs = np.imag(Zs_rig)
    alpha = 1.0 - np.abs(R_vec) ** 2

    # Intrínsecos
    radicando = (1.0 + R_vec) ** 2 - (P3_A) ** 2
    Zc_rigido = Z0 * np.sqrt(radicando) / (1.0 - R_vec + 1e-12)
    Zc_rigido = np.where(np.real(Zc_rigido) < 0, -Zc_rigido, Zc_rigido)

    num_X = (1.0 + R_vec) + (Zc_rigido / Z0) * (1.0 - R_vec)
    X_rigido = num_X / (P3_A + 1e-12)

    Re_kc = np.unwrap(np.angle(X_rigido)) / d
    Im_kc = -np.log(np.abs(X_rigido) + 1e-12) / d
    kc_rigido = Re_kc + 1j * Im_kc

    return Zc_rigido, kc_rigido, Zs_rig, Re_Zs, Im_Zs, R_3microf, alpha


def calcular_Zc_kc_cavidad(R_vec, P1_vec, P3_cav_vec, freqs, d, L_cav, x1):
    """
    Extrae propiedades intrínsecas y variables macroscópicas completas
    (Zs, Re_Zs, Im_Zs, R, alpha) para la condición Cavidad (L = 15 mm).
    """
    k0_vec = 2.0 * np.pi * freqs / C0
    Pin_dinamico = P1_vec / (
        np.exp(1j * k0_vec * x1) + R_vec * np.exp(-1j * k0_vec * x1)
    )
    P3_A = P3_cav_vec / Pin_dinamico

    # Macroscópicos
    R_3microf = R_vec
    Zs_cav = Z0 * (1.0 + R_vec) / (1.0 - R_vec + 1e-12)
    Re_Zs = np.real(Zs_cav)
    Im_Zs = np.imag(Zs_cav)
    alpha = 1.0 - np.abs(R_vec) ** 2

    # Intrínsecos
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

    return Zc_cavidad, kc_cavidad, Zs_cav, Re_Zs, Im_Zs, R_3microf, alpha


# =============================================================================
# BLOQUE 5: FUSIÓN ESPECTRAL SUAVE (Zc_recuperada y kc_recuperada)
# =============================================================================
def fusionar_curvas_suave(
    freqs, Zc_cavidad, kc_cavidad, Zc_rigido, kc_rigido, f_cross=800.0, df_blend=100.0
):
    k_slope = 4.0 / df_blend
    w_rig = 1.0 / (1.0 + np.exp(-k_slope * (freqs - f_cross)))
    w_cav = 1.0 - w_rig
    Zc_recuperada = w_cav * Zc_cavidad + w_rig * Zc_rigido
    kc_recuperada = w_cav * kc_cavidad + w_rig * kc_rigido
    return Zc_recuperada, kc_recuperada


# =============================================================================
# BLOQUE 6: CÁLCULO DE ERRORES Y UTILIDADES
# =============================================================================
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
# BLOQUE 7: CARGA DE DATOS EXPERIMENTALES DE LABORATORIO (O SINTÉTICOS DE PRUEBA)
# =============================================================================
def cargar_datos_laboratorio(
    ruta_rigido="medicion_pared_rigida.txt", ruta_cavidad="medicion_cavidad_15mm.txt"
):
    """
    Carga los archivos de texto exportados del laboratorio.
    Formato esperado: [frecuencia(Hz), P1_real, P1_imag, P2_real, P2_imag, P3_real, P3_imag]
    Si no existen, genera espectros de calibración sintéticos acoplados al modelo JCA con ruido.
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
            "[INFO] Archivos de laboratorio no detectados. Generando espectros sintéticos experimentales de calibración..."
        )
        freqs = np.linspace(100, 4000, 500)
        d_sim = 0.020
        L_sim = 0.020
        x1_sim = 0.100
        s_sim = 0.020
        x2_sim = x1_sim - s_sim
        k0_sim = 2.0 * np.pi * freqs / C0

        rho_eq_ref, K_eq_ref = jca_properties(freqs, **params_entrada)
        Zc_ref = np.sqrt(rho_eq_ref * K_eq_ref)
        kc_ref = 2.0 * np.pi * freqs * np.sqrt(rho_eq_ref / K_eq_ref)

        # Monocapa (L = 0)
        Zs_rig_ref = -1j * Zc_ref / np.tan(kc_ref * d_sim + 1e-12)
        R_rig_ref = (Zs_rig_ref - Z0) / (Zs_rig_ref + Z0)

        # Bicapa (L = 20 mm)
        Zb_ref = -1j * Z0 / np.tan(k0_sim * L_sim + 1e-12)
        Zs_cav_ref = (
            Zc_ref
            * (Zb_ref + 1j * Zc_ref * np.tan(kc_ref * d_sim))
            / (Zc_ref + 1j * Zb_ref * np.tan(kc_ref * d_sim) + 1e-12)
        )
        R_cav_ref = (Zs_cav_ref - Z0) / (Zs_cav_ref + Z0)

        np.random.seed(42)
        noise_level = 0.002

        # Presiones Rígido
        # --- 1. Pared Rígida (L = 0 mm) ---

        P1_rig_base = 1.0 * (
            np.exp(1j * k0_sim * x1_sim) + R_rig_ref * np.exp(-1j * k0_sim * x1_sim)
        )

        # Despeje explícito de Pin: Pin = P1 / (e^{j k0 x1} + R e^{-j k0 x1})
        Pin_rig = P1_rig_base / (
            np.exp(1j * k0_sim * x1_sim) + R_rig_ref * np.exp(-1j * k0_sim * x1_sim)
        )

        P1_rig = Pin_rig * (
            np.exp(1j * k0_sim * x1_sim) + R_rig_ref * np.exp(-1j * k0_sim * x1_sim)
        )
        P2_rig = Pin_rig * (
            np.exp(1j * k0_sim * x2_sim) + R_rig_ref * np.exp(-1j * k0_sim * x2_sim)
        )
        P3_rig = Pin_rig * (1.0 + R_rig_ref) / (np.cos(kc_ref * d_sim) + 1e-12)

        P1_rig += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )
        P2_rig += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )
        P3_rig += noise_level * (
            np.random.randn(len(freqs)) + 1j * np.random.randn(len(freqs))
        )

        # --- 2. Cavidad de Aire (L = 15 mm) ---

        P1_cav_base = 1.0 * (
            np.exp(1j * k0_sim * x1_sim) + R_cav_ref * np.exp(-1j * k0_sim * x1_sim)
        )

        # Despeje explícito de Pin: Pin = P1 / (e^{j k0 x1} + R e^{-j k0 x1})
        Pin_cav = P1_cav_base / (
            np.exp(1j * k0_sim * x1_sim) + R_cav_ref * np.exp(-1j * k0_sim * x1_sim)
        )

        P1_cav = Pin_cav * (
            np.exp(1j * k0_sim * x1_sim) + R_cav_ref * np.exp(-1j * k0_sim * x1_sim)
        )
        P2_cav = Pin_cav * (
            np.exp(1j * k0_sim * x2_sim) + R_cav_ref * np.exp(-1j * k0_sim * x2_sim)
        )
        denom_p3_cav = np.cos(kc_ref * d_sim) * np.cos(k0_sim * L_sim) - (
            Zc_ref / Z0
        ) * np.sin(kc_ref * d_sim) * np.sin(k0_sim * L_sim)
        P3_cav = (
            Pin_cav
            * (1.0 + R_cav_ref)
            * np.cos(k0_sim * L_sim)
            / (denom_p3_cav + 1e-12)
        )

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
# SCRIPT PRINCIPAL: EJECUCIÓN MODULAR Y VALIDACIÓN FLEXIBLE
# =============================================================================
def ejecutar_script_maestro():
    print("=========================================================")
    print("SCRIPT MAESTRO FLEXIBLE: EXPERIMENTAL Y/O FEM (DOLFINx)")
    print("=========================================================")

    # -------------------------------------------------------------------------
    # BANDERAS DE SELECCIÓN OPERATIVA
    # -------------------------------------------------------------------------
    CORRER_EXPERIMENTAL = True  # True: Lee laboratorio (.txt) | False: Omite el Lab
    CORRER_FEM = True  # True: Resuelve Helmholtz FEM   | False: Omite DOLFINx

    # Directorio de salida adaptativo
    try:
        scratch_dir = "/workspace/scratch"
        os.makedirs(scratch_dir, exist_ok=True)
    except (PermissionError, OSError):
        scratch_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. PARÁMETROS GEOMÉTRICOS DEL ENSAYO
    d = 0.020  # Espesor muestra porosa (20 mm)
    L_cav = 0.020  # Cavidad posterior (20 mm)
    x1 = 0.100  # Micrófono 1 (100 mm)
    s = 0.020  # Separación M1-M2 (20 mm)
    x2 = x1 - s

    if not CORRER_EXPERIMENTAL and not CORRER_FEM:
        print(
            "[ALERTA] Ambas banderas están en False. No hay datos para procesar ni graficar."
        )
        return

    # Inicialización defensiva de vectores y máscaras
    freqs = np.linspace(100, 4000, 500)
    mask_util = freqs >= 300.0
    label_ref = "DOLFINx FEM"

    # =============================================================================
    # BLOQUE A: PROCESAMIENTO EXPERIMENTAL DE LABORATORIO (SI ESTÁ ACTIVO)
    # =============================================================================
    if CORRER_EXPERIMENTAL:
        archivo_sin_cavidad = "medicion_pared_rigida.txt"
        archivo_con_cavidad = "medicion_cavidad_15mm.txt"

        (
            freqs,
            (P1_rig_exp, P2_rig_exp, P3_rig_exp),
            (P1_cav_exp, P2_cav_exp, P3_cav_exp),
        ) = cargar_datos_laboratorio(archivo_sin_cavidad, archivo_con_cavidad)
        mask_util = freqs >= 300.0

        # Post-Procesamiento Analítico Directo
        _, R_rig_exp = obtener_H12_y_R(P1_rig_exp, P2_rig_exp, freqs, x1, x2)
        alpha_exp_rig = 1.0 - np.abs(R_rig_exp) ** 2
        Zs_rig_exp = Z0 * (1.0 + R_rig_exp) / (1.0 - R_rig_exp + 1e-12)
        Re_Zs_exp_rig, Im_Zs_exp_rig = np.real(Zs_rig_exp), np.imag(Zs_rig_exp)

        _, R_cav_exp = obtener_H12_y_R(P1_cav_exp, P2_cav_exp, freqs, x1, x2)
        alpha_exp_cav = 1.0 - np.abs(R_cav_exp) ** 2
        Zs_cav_exp = Z0 * (1.0 + R_cav_exp) / (1.0 - R_cav_exp + 1e-12)
        Re_Zs_exp_cav, Im_Zs_exp_cav = np.real(Zs_cav_exp), np.imag(Zs_cav_exp)

        # Reconstrucción de Parámetros Intrínsecas
        Zc_rig_exp, kc_rig_exp = calcular_Zc_kc_rigido(
            R_rig_exp, P1_rig_exp, P3_rig_exp, freqs, d, x1
        )[:2]
        Zc_cav_exp, kc_cav_exp = calcular_Zc_kc_cavidad(
            R_cav_exp, P1_cav_exp, P3_cav_exp, freqs, d, L_cav, x1
        )[:2]
        Zc_exp_recup, kc_exp_recup = fusionar_curvas_suave(
            freqs, Zc_cav_exp, kc_cav_exp, Zc_rig_exp, kc_rig_exp, f_cross=800.0
        )

    # =============================================================================
    # BLOQUE B: RESOLVEDOR NUMÉRICO POR ELEMENTOS FINITOS (SI ESTÁ ACTIVO)
    # =============================================================================
    if CORRER_FEM:
        print("[INFO] Ejecutando simulación de la parte FEM en DOLFINx...")
        fem_solver_mono = Tubo3MicrofonosFEM(d=d, L_cav=0.0, x1=x1, x2=x2)
        fem_solver_bicapa = Tubo3MicrofonosFEM(d=d, L_cav=L_cav, x1=x1, x2=x2)

        P1_rig_fem_list, P2_rig_fem_list, P3_rig_fem_list = [], [], []
        P1_cav_fem_list, P2_cav_fem_list, P3_cav_fem_list = [], [], []

        for f in freqs:
            p1, p2, p3 = fem_solver_mono.resolver_presiones(f, params_entrada)
            P1_rig_fem_list.append(p1)
            P2_rig_fem_list.append(p2)
            P3_rig_fem_list.append(p3)

            p1_c, p2_c, p3_c = fem_solver_bicapa.resolver_presiones(f, params_entrada)
            P1_cav_fem_list.append(p1_c)
            P2_cav_fem_list.append(p2_c)
            P3_cav_fem_list.append(p3_c)

        P1_rig_fem, P2_rig_fem, P3_rig_fem = (
            np.array(P1_rig_fem_list),
            np.array(P2_rig_fem_list),
            np.array(P3_rig_fem_list),
        )
        P1_cav_fem, P2_cav_fem, P3_cav_fem = (
            np.array(P1_cav_fem_list),
            np.array(P2_cav_fem_list),
            np.array(P3_cav_fem_list),
        )

        # Reconstrucción Numérica Coeficientes Macroscópicos e Intrínsecos
        _, R_rig_fem = obtener_H12_y_R(P1_rig_fem, P2_rig_fem, freqs, x1, x2)
        (
            Zc_rig_fem,
            kc_rig_fem,
            Zs_rig_fem,
            Re_Zs_fem_rig,
            Im_Zs_fem_rig,
            _,
            alpha_fem_rig,
        ) = calcular_Zc_kc_rigido(R_rig_fem, P1_rig_fem, P3_rig_fem, freqs, d, x1)

        _, R_cav_fem = obtener_H12_y_R(P1_cav_fem, P2_cav_fem, freqs, x1, x2)
        (
            Zc_cav_fem,
            kc_cav_fem,
            Zs_cav_fem,
            Re_Zs_fem_cav,
            Im_Zs_fem_cav,
            _,
            alpha_fem_cav,
        ) = calcular_Zc_kc_cavidad(
            R_cav_fem, P1_cav_fem, P3_cav_fem, freqs, d, L_cav, x1
        )

        Zc_fem_recup, kc_fem_recup = fusionar_curvas_suave(
            freqs, Zc_cav_fem, kc_cav_fem, Zc_rig_fem, kc_rig_fem, f_cross=800.0
        )

    # =============================================================================
    # BLOQUE C: EVALUACIÓN DE MATRICES DE ERROR EN CASO DE SUPERPOSICIÓN TOTAL
    # =============================================================================
    # Inicialización de cadenas de títulos dinámicas
    t_mono_zs, t_mono_alpha = (
        r"Impedancia Superficial Absoluta $Z_s(\omega)$",
        r"Coeficiente de Absorción Sonora $\alpha(f)$",
    )
    t_bic_zs, t_bic_alpha = (
        r"Impedancia Superficial Absoluta $Z_s(\omega)$",
        r"Coeficiente de Absorción Sonora $\alpha(f)$",
    )
    t_int_zc, t_int_kc = (
        r"Impedancia Característica del Material Poroso $Z_c(\omega)$",
        r"Número de Onda del Material Poroso $k_c(\omega)$",
    )

    if CORRER_EXPERIMENTAL and CORRER_FEM:
        err_Zs_mono = calcular_error_relativo(Zs_rig_exp, Zs_rig_fem, mask_util)
        err_alpha_mono = calcular_error_relativo(
            alpha_exp_rig, alpha_fem_rig, mask_util
        )
        err_Zs_bicapa = calcular_error_relativo(Zs_cav_exp, Zs_cav_fem, mask_util)
        err_alpha_bicapa = calcular_error_relativo(
            alpha_exp_cav, alpha_fem_cav, mask_util
        )
        err_Zc_recup_util = calcular_error_relativo(
            Zc_exp_recup, Zc_fem_recup, mask_util
        )
        err_kc_recup_util = calcular_error_relativo(
            kc_exp_recup, kc_fem_recup, mask_util
        )

        print(
            "\n--- ERRORES RELATIVOS DE SUPERPOSICIÓN EXPERIMENTAL VS FEM (f >= 300 Hz) ---"
        )
        print(f"1. Zs Monocapa (Pared Rígida): err = {err_Zs_mono:.2f} %")
        print(f"2. Alpha Monocapa (Pared Rígida): err = {err_alpha_mono:.2f} %")
        print(
            f"3. Zs Bicapa (Cavidad {L_cav * 1000:.0f}mm): err = {err_Zs_bicapa:.2f} %"
        )
        print(
            f"4. Alpha Bicapa (Cavidad {L_cav * 1000:.0f}mm): err = {err_alpha_bicapa:.2f} %"
        )
        print(f"5. Zc Intrínseca (Fusión 3-Mic): err = {err_Zc_recup_util:.2f} %")
        print(f"6. kc Intrínseco (Fusión 3-Mic): err = {err_kc_recup_util:.2f} %")

        t_mono_zs += f" (err={err_Zs_mono:.2f}%)"
        t_mono_alpha += f" (err={err_alpha_mono:.2f}%)"
        t_bic_zs += f" (err={err_Zs_bicapa:.2f}%)"
        t_bic_alpha += f" (err={err_alpha_bicapa:.2f}%)"
        t_int_zc += f" (err={err_Zc_recup_util:.2f}%)"
        t_int_kc += f" (err={err_kc_recup_util:.2f}%)"

    # =============================================================================
    # BLOQUE D: CONFIGURACIÓN DINÁMICA DE REPORTES GRÁFICOS (300 DPI + PDF)
    # =============================================================================
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 12,
            "axes.labelsize": 13,
            "axes.titlesize": 14,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "legend.fontsize": 11,
            "axes.linewidth": 1.2,
        }
    )

    # -------------------------------------------------------------------------
    # FIGURA I: VALIDACIÓN MACROSCÓPICA SISTEMA MONOCAPA (PARED RÍGIDA L = 0 mm)
    # -------------------------------------------------------------------------
    figI, (axM1, axM2) = plt.subplots(1, 2, figsize=(16, 6.8), dpi=150)
    axM1_r, axM1_i = axM1, axM1.twinx()

    if CORRER_EXPERIMENTAL:
        axM1_r.plot(
            freqs,
            Re_Zs_exp_rig,
            color="#009e73",
            lw=3.0,
            label=r"Re($Z_s$) Laboratorio Real",
        )
        axM1_i.plot(
            freqs,
            Im_Zs_exp_rig,
            color="#e69f00",
            lw=3.0,
            label=r"Im($Z_s$) Laboratorio Real",
        )
        axM2.plot(
            freqs, alpha_exp_rig, color="#009e73", lw=3.0, label="Laboratorio Real"
        )

    if CORRER_FEM:
        axM1_r.plot(
            freqs,
            Re_Zs_fem_rig,
            color="#0072b2",
            lw=2.5,
            ls="--",
            label=f"Re($Z_s$) {label_ref}",
        )
        axM1_i.plot(
            freqs,
            Im_Zs_fem_rig,
            color="#d55e00",
            lw=2.5,
            ls="--",
            label=f"Im($Z_s$) {label_ref}",
        )
        axM2.plot(
            freqs,
            alpha_fem_rig,
            color="#0072b2",
            lw=2.5,
            ls="--",
            label=f"{label_ref}",
        )

    axM1_r.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    axM1_r.set_ylabel(
        "Componente Real [Pa·s/m]", color="#0072b2", fontweight="bold", labelpad=8
    )
    axM1_r.tick_params(axis="y", labelcolor="#0072b2", width=1.2, length=5)
    axM1_r.tick_params(axis="x", width=1.2, length=5)
    axM1_r.grid(True, linestyle="--", alpha=0.4)

    axM1_i.set_ylabel(
        "Componente Imaginaria [Pa·s/m]",
        color="#d55e00",
        fontweight="bold",
        labelpad=8,
    )
    axM1_i.tick_params(axis="y", labelcolor="#d55e00", width=1.2, length=5)

    linesI = [l for l in axM1_r.get_lines() + axM1_i.get_lines()]
    axM1_r.legend(
        linesI,
        [l.get_label() for l in linesI],
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    axM1_r.set_title(t_mono_zs, fontweight="bold", pad=10)
    declutter_ax(axM1)
    axM1_i.spines["right"].set_visible(True)
    axM1_i.spines["right"].set_color("#888888")

    axM2.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    axM2.set_ylabel(
        r"Coeficiente de Absorción $\alpha$ [-]", fontweight="bold", labelpad=8
    )
    axM2.set_ylim(0, 1.05)
    axM2.tick_params(axis="both", width=1.2, length=5)
    axM2.grid(True, linestyle="--", alpha=0.4)
    axM2.legend(
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    axM2.set_title(t_mono_alpha, fontweight="bold", pad=10)
    declutter_ax(axM2)

    figI.suptitle(
        "Validación Macroscópica: Sistema Monocapa (Pared Rígida $L = 0$ mm)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    figI.tight_layout(rect=[0, 0, 1, 0.93])
    figI.savefig(
        os.path.join(scratch_dir, "fig1_mediciones_brutas.png"),
        dpi=300,
        bbox_inches="tight",
    )
    figI.savefig(
        os.path.join(scratch_dir, "fig1_mediciones_brutas.pdf"),
        bbox_inches="tight",
    )

    # -------------------------------------------------------------------------
    # FIGURA II: VALIDACIÓN MACROSCÓPICA SISTEMA BICAPA (CAVIDAD L = 15 mm)
    # -------------------------------------------------------------------------
    figII, (axB1, axB2) = plt.subplots(1, 2, figsize=(16, 6.8), dpi=150)
    axB1_r, axB1_i = axB1, axB1.twinx()

    if CORRER_EXPERIMENTAL:
        axB1_r.plot(
            freqs,
            Re_Zs_exp_cav,
            color="#009e73",
            lw=3.0,
            label=r"Re($Z_s$) Laboratorio Real",
        )
        axB1_i.plot(
            freqs,
            Im_Zs_exp_cav,
            color="#e69f00",
            lw=3.0,
            label=r"Im($Z_s$) Laboratorio Real",
        )
        axB2.plot(
            freqs, alpha_exp_cav, color="#009e73", lw=3.0, label="Laboratorio Real"
        )

    if CORRER_FEM:
        axB1_r.plot(
            freqs,
            Re_Zs_fem_cav,
            color="#0072b2",
            lw=2.5,
            ls="--",
            label=f"Re($Z_s$) {label_ref}",
        )
        axB1_i.plot(
            freqs,
            Im_Zs_fem_cav,
            color="#d55e00",
            lw=2.5,
            ls="--",
            label=f"Im($Z_s$) {label_ref}",
        )
        axB2.plot(
            freqs,
            alpha_fem_cav,
            color="#0072b2",
            lw=2.5,
            ls="--",
            label=f"{label_ref}",
        )

    axB1_r.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    axB1_r.set_ylabel(
        "Componente Real [Pa·s/m]", color="#0072b2", fontweight="bold", labelpad=8
    )
    axB1_r.tick_params(axis="y", labelcolor="#0072b2", width=1.2, length=5)
    axB1_r.tick_params(axis="x", width=1.2, length=5)
    axB1_r.grid(True, linestyle="--", alpha=0.4)

    axB1_i.set_ylabel(
        "Componente Imaginaria [Pa·s/m]",
        color="#d55e00",
        fontweight="bold",
        labelpad=8,
    )
    axB1_i.tick_params(axis="y", labelcolor="#d55e00", width=1.2, length=5)

    linesII = [l for l in axB1_r.get_lines() + axB1_i.get_lines()]
    axB1_r.legend(
        linesII,
        [l.get_label() for l in linesII],
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    axB1_r.set_title(t_bic_zs, fontweight="bold", pad=10)
    declutter_ax(axB1)
    axB1_i.spines["right"].set_visible(True)
    axB1_i.spines["right"].set_color("#888888")

    axB2.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    axB2.set_ylabel(
        r"Coeficiente de Absorción $\alpha$ [-]", fontweight="bold", labelpad=8
    )
    axB2.set_ylim(0, 1.05)
    axB2.tick_params(axis="both", width=1.2, length=5)
    axB2.grid(True, linestyle="--", alpha=0.4)
    axB2.legend(
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    axB2.set_title(t_bic_alpha, fontweight="bold", pad=10)
    declutter_ax(axB2)

    figII.suptitle(
        f"Validación Macroscópica: Sistema Bicapa (Cavidad Posterior $L = {L_cav * 1000:.1f}$ mm)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    figII.tight_layout(rect=[0, 0, 1, 0.93])
    figII.savefig(
        os.path.join(scratch_dir, "fig4_val_macroscopica_tmm.png"),
        dpi=300,
        bbox_inches="tight",
    )
    figII.savefig(
        os.path.join(scratch_dir, "fig4_val_macroscopica_tmm.pdf"),
        bbox_inches="tight",
    )

    # -------------------------------------------------------------------------
    # FIGURA III: VALIDACIÓN INTRÍNSECA DEL MATERIAL POROSO FUSIONADO (Zc y kc)
    # -------------------------------------------------------------------------
    figIII, (axC1, axC2) = plt.subplots(1, 2, figsize=(16, 6.8), dpi=150)
    axC1_r, axC1_i = axC1, axC1.twinx()
    axC2_r, axC2_i = axC2, axC2.twinx()

    if CORRER_EXPERIMENTAL:
        axC1_r.plot(
            freqs,
            np.real(Zc_exp_recup),
            color="#009e73",
            lw=3.0,
            label=r"Re($Z_c$) Laboratorio Real",
        )
        axC1_i.plot(
            freqs,
            np.imag(Zc_exp_recup),
            color="#e69f00",
            lw=3.0,
            label=r"Im($Z_c$) Laboratorio Real",
        )
        axC2_r.plot(
            freqs,
            np.real(kc_exp_recup),
            color="#009e73",
            lw=3.0,
            label=r"Re($k_c$) Laboratorio Real",
        )
        axC2_i.plot(
            freqs,
            np.imag(kc_exp_recup),
            color="#e69f00",
            lw=3.0,
            label=r"Im($k_c$) Laboratorio Real",
        )

    if CORRER_FEM:
        axC1_r.plot(
            freqs,
            np.real(Zc_fem_recup),
            color="#0072b2",
            lw=2.5,
            ls="--",
            label=f"Re($Z_c$) {label_ref}",
        )
        axC1_i.plot(
            freqs,
            np.imag(Zc_fem_recup),
            color="#d55e00",
            lw=2.5,
            ls="--",
            label=f"Im($Z_c$) {label_ref}",
        )
        axC2_r.plot(
            freqs,
            np.real(kc_fem_recup),
            color="#0072b2",
            lw=2.5,
            ls="--",
            label=f"Re($k_c$) {label_ref}",
        )
        axC2_i.plot(
            freqs,
            np.imag(kc_fem_recup),
            color="#d55e00",
            lw=2.5,
            ls="--",
            label=f"Im($k_c$) {label_ref}",
        )

    axC1_r.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    axC1_r.set_ylabel(
        "Parte Real [Pa·s/m]", color="#0072b2", fontweight="bold", labelpad=8
    )
    axC1_r.tick_params(axis="y", labelcolor="#0072b2", width=1.2, length=5)
    axC1_r.tick_params(axis="x", width=1.2, length=5)
    axC1_r.grid(True, linestyle="--", alpha=0.4)
    axC1_i.set_ylabel(
        "Parte Imaginaria [Pa·s/m]",
        color="#d55e00",
        fontweight="bold",
        labelpad=8,
    )
    axC1_i.tick_params(axis="y", labelcolor="#d55e00", width=1.2, length=5)

    linesIII_zc = [l for l in axC1_r.get_lines() + axC1_i.get_lines()]
    axC1_r.legend(
        linesIII_zc,
        [l.get_label() for l in linesIII_zc],
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    axC1_r.set_title(t_int_zc, fontweight="bold", pad=10)
    declutter_ax(axC1)
    axC1_i.spines["right"].set_visible(True)
    axC1_i.spines["right"].set_color("#888888")

    axC2_r.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    axC2_r.set_ylabel(
        "Parte Real [rad/m]", color="#0072b2", fontweight="bold", labelpad=8
    )
    axC2_r.tick_params(axis="y", labelcolor="#0072b2", width=1.2, length=5)
    axC2_r.tick_params(axis="x", width=1.2, length=5)
    axC2_r.grid(True, linestyle="--", alpha=0.4)

    axC2_i.set_ylabel(
        "Parte Imaginaria [Np/m]",
        color="#d55e00",
        fontweight="bold",
        labelpad=8,
    )
    axC2_i.tick_params(axis="y", labelcolor="#d55e00", width=1.2, length=5)

    linesIII_kc = [l for l in axC2_r.get_lines() + axC2_i.get_lines()]
    axC2_r.legend(
        linesIII_kc,
        [l.get_label() for l in linesIII_kc],
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    axC2_r.set_title(t_int_kc, fontweight="bold", pad=10)
    declutter_ax(axC2)
    axC2_i.spines["right"].set_visible(True)
    axC2_i.spines["right"].set_color("#888888")

    figIII.suptitle(
        "Validación Intrínseca: Propiedades Complejas del Fluido Equivalente Fusionado",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    figIII.tight_layout(rect=[0, 0, 1, 0.93])
    figIII.savefig(
        os.path.join(scratch_dir, "fig3_val_intrinseca_zc_kc.png"),
        dpi=300,
        bbox_inches="tight",
    )
    figIII.savefig(
        os.path.join(scratch_dir, "fig3_val_intrinseca_zc_kc.pdf"),
        bbox_inches="tight",
    )

    # Copiar archivos generados (PNG 300 DPI + PDF vectorial) a /workspace/out/
    out_publish_dir = "/workspace/out"
    if os.path.exists(out_publish_dir):
        import shutil

        for fname in [
            "fig1_mediciones_brutas.png",
            "fig1_mediciones_brutas.pdf",
            "fig4_val_macroscopica_tmm.png",
            "fig4_val_macroscopica_tmm.pdf",
            "fig3_val_intrinseca_zc_kc.png",
            "fig3_val_intrinseca_zc_kc.pdf",
        ]:
            src_file = os.path.join(scratch_dir, fname)
            dst_file = os.path.join(out_publish_dir, fname)
            if os.path.exists(src_file):
                shutil.copy(src_file, dst_file)
        script_src = os.path.abspath(__file__)
        shutil.copy(
            script_src,
            os.path.join(out_publish_dir, "Master_Validacion_Acustica_JCA.py"),
        )

    print("\n[INFO] Desplegando las Figuras de Validación en ventanas interactivas...")
    plt.show()

    print("\n=========================================================")
    print("¡PROCESAMIENTO Y CONFIGURACIÓN MODULAR CON ÉXITO!")
    print("=========================================================")


if __name__ == "__main__":
    ejecutar_script_maestro()
