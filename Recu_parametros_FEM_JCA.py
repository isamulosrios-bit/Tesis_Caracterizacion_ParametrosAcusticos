# =============================================================================
# IMPORTS COMPATIBLES MULTIVERSION DOLFINx Y SCIPY
# =============================================================================
import dolfinx
import matplotlib.pyplot as plt
import numpy as np
import ufl
from dolfinx import fem, geometry, mesh
from mpi4py import MPI
from petsc4py import PETSc

try:
    from dolfinx.fem.petsc import LinearProblem
except ImportError:
    try:
        from dolfinx.fem import LinearProblem
    except ImportError:
        import dolfinx.fem.petsc

        LinearProblem = dolfinx.fem.petsc.LinearProblem

try:
    from scipy.optimize import minimize
except ImportError:
    raise ModuleNotFoundError(
        "La librería 'scipy' no está instalada en tu entorno de Python. "
        "Ejecuta en tu terminal: 'pip install scipy'."
    )


def get_function_space(domain, elem_tuple):
    if hasattr(fem, "functionspace"):
        return fem.functionspace(domain, elem_tuple)
    else:
        return fem.FunctionSpace(domain, elem_tuple)


# Constantes físicas universales del aire
RHO0 = 1.225  # Densidad del aire (kg/m3)
C0 = 343.0  # Velocidad del sonido (m/s)
Z0 = RHO0 * C0  # Impedancia característica del aire (Pa s / m)
P0 = 101325.0  # Presión atmosférica estática (Pa)
GAMMA = 1.40  # Coeficiente de expansión adiabática
PR = 0.71  # Número de Prandtl
ETA = 1.81e-5  # Viscosidad dinámica del aire (Pa s)

# =============================================================================
# BLOQUE 1: MODELO TEÓRICO JCA Y PARÁMETROS NO ACÚSTICOS DE ENTRADA (Material Poroso)
# =============================================================================
params_entrada = {
    "phi": 0.994,  # Porosidad
    "sigma": 10934.0,  # Resistividad estática al flujo (N s / m^4)
    "alpha_inf": 1.04,  # Tortuosidad
    "Lambda_v": 92e-6,  # Longitud característica viscosa (m)
    "Lambda_t": 197e-6,  # Longitud característica térmica (m)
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
# BLOQUE 3: EXTRAER PRESIONES Y CÁLCULO DE H12 Y R (SIN Zs)
# =============================================================================
def obtener_H12_y_R(P1_vec, P2_vec, freqs, x1, x2):
    s = x1 - x2
    k0_vec = 2.0 * np.pi * freqs / C0
    H12_vec = P2_vec / P1_vec
    R_vec = (
        (H12_vec - np.exp(-1j * k0_vec * s)) / (np.exp(1j * k0_vec * s) - H12_vec)
    ) * np.exp(2j * k0_vec * x1)
    return H12_vec, R_vec


# =============================================================================
# BLOQUE 4: FÓRMULAS EXPLÍCITAS REALISTAS
# =============================================================================
def calcular_Zc_kc_rigido(R_vec, P1_vec, P3_rig_vec, freqs, d, x1):
    """
    Calcula Zc y kc para la condición rígida calculando Pin dinámicamente
    a partir de P1 y R, tal como se realiza en un ensayo experimental real.
    """
    # Constantes físicas dependientes de la frecuencia
    k0_vec = 2.0 * np.pi * freqs / C0

    # 1. Despeje experimental de Pin para cada frecuencia (Convención e^{+jωt})
    # Onda incidente en x = -x1 => e^{-jk0*(-x1)} = e^{+jk0*x1}
    # Onda reflejada en x = -x1 => R * e^{+jk0*(-x1)} = R * e^{-jk0*x1}
    Pin_dinamico = P1_vec / (
        np.exp(1j * k0_vec * x1) + R_vec * np.exp(-1j * k0_vec * x1)
    )

    # 2. Presión P3 normalizada con el Pin real calculado dependiente de P1 y R
    P3_A = P3_rig_vec / Pin_dinamico

    # FÓRMULA 1: Zc(w)^rigido
    radicando = (1.0 + R_vec) ** 2 - (P3_A) ** 2
    Zc_rigido = Z0 * np.sqrt(radicando) / (1.0 - R_vec)
    Zc_rigido = np.where(np.real(Zc_rigido) < 0, -Zc_rigido, Zc_rigido)

    # FÓRMULA 2: kc(w)^rigido
    X_rigido = ((1.0 + R_vec) + (Zc_rigido / Z0) * (1.0 - R_vec)) / P3_A

    Re_kc = np.unwrap(np.angle(X_rigido)) / d
    Im_kc = -np.log(np.abs(X_rigido)) / d
    kc_rigido = Re_kc + 1j * Im_kc

    return Zc_rigido, kc_rigido


# =============================================================================
# BLOQUE 4 (CONTINUACIÓN): FÓRMULAS EXPLÍCITAS REALISTAS (Condición Cavidad)
# =============================================================================
def calcular_Zc_kc_cavidad(R_vec, P1_vec, P3_cav_vec, freqs, d, L_cav, x1):
    """
    Calcula Zc y kc para la condición con cavidad trasera calculando Pin
    dinámicamente a partir de P1 y R, emulando un ensayo de laboratorio real.
    """
    # Constantes físicas dependientes de la frecuencia
    k0_vec = 2.0 * np.pi * freqs / C0

    # 1. Despeje experimental de Pin para cada frecuencia (Convención e^{+jωt})
    # Onda incidente en x = -x1 => e^{-jk0*(-x1)} = e^{+jk0*x1}
    # Onda reflejada en x = -x1 => R * e^{+jk0*(-x1)} = R * e^{-jk0*x1}
    Pin_dinamico = P1_vec / (
        np.exp(1j * k0_vec * x1) + R_vec * np.exp(-1j * k0_vec * x1)
    )

    # 2. Presión P3 al fondo de la cavidad normalizada con el Pin real calculado
    P3_A = P3_cav_vec / Pin_dinamico

    # FÓRMULA 3: Zc(w)^cavidad
    num_Zc = (1.0 + R_vec) ** 2 - (P3_A) ** 2 * (np.cos(k0_vec * L_cav) ** 2)
    den_Zc = (1.0 - R_vec) ** 2 + (P3_A) ** 2 * (np.sin(k0_vec * L_cav) ** 2)
    Zc_cavidad = Z0 * np.sqrt(num_Zc / den_Zc)
    Zc_cavidad = np.where(np.real(Zc_cavidad) < 0, -Zc_cavidad, Zc_cavidad)

    # FÓRMULA 4: kc(w)^cavidad (Pin_dinamico se cancela rigurosamente en num_X y den_X)
    num_X = (1.0 + R_vec) + (Zc_cavidad / Z0) * (1.0 - R_vec)
    den_X = P3_A * np.cos(k0_vec * L_cav) + 1j * (Zc_cavidad / Z0) * P3_A * np.sin(
        k0_vec * L_cav
    )
    X_cavidad = num_X / den_X

    Re_kc = np.unwrap(np.angle(X_cavidad)) / d
    Im_kc = -np.log(np.abs(X_cavidad)) / d
    kc_cavidad = Re_kc + 1j * Im_kc

    return Zc_cavidad, kc_cavidad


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
# BLOQUE 6 CORREGIDO: OPTIMIZACIÓN CON ESCALADO ADIMENSIONAL
# =============================================================================
def optimizar_5_parametros_jca(freqs, Zc_recuperada, kc_recuperada):
    # Rangos físicos de búsqueda [min, max]
    bounds_fisicos = np.array(
        [
            [0.90, 0.999],  # phi
            [5000.0, 25000.0],  # sigma (Pa s / m^2)
            [1.00, 1.30],  # alpha_inf
            [20e-6, 150e-6],  # Lambda_v (m)
            [50e-6, 300e-6],  # Lambda_t (m)
        ]
    )

    p_min = bounds_fisicos[:, 0]
    p_max = bounds_fisicos[:, 1]

    # Función de transformación: de x en [0, 1] a parámetros físicos reales
    def x_a_param(x):
        return p_min + x * (p_max - p_min)

    # Función objetivo que trabaja en el espacio adimensional
    def funcion_costo_escalada(x):
        phi, sigma, alpha_inf, Lambda_v, Lambda_t = x_a_param(x)

        # Penalización si no se cumple la condición física Lambda_t >= Lambda_v
        if Lambda_t < Lambda_v:
            return 1e6

        # Modelo teórico con los parámetros des-escalados
        rho_eq, K_eq = jca_properties(freqs, phi, sigma, alpha_inf, Lambda_v, Lambda_t)
        Zc_model = np.sqrt(rho_eq * K_eq)
        kc_model = (2.0 * np.pi * freqs) * np.sqrt(rho_eq / K_eq)

        # Residuales complejos normalizados
        err_Zc = np.linalg.norm(Zc_model - Zc_recuperada) / np.linalg.norm(
            Zc_recuperada
        )
        err_kc = np.linalg.norm(kc_model - kc_recuperada) / np.linalg.norm(
            kc_recuperada
        )
        return err_Zc + err_kc

    # En el espacio adimensional, todos los límites son [0, 1] para cada parámetro
    bounds_01 = [(0.0, 1.0)] * 5

    # Semilla inicial en el espacio adimensional (centro del rango = 0.5)
    x0 = np.array([0.5, 0.5, 0.5, 0.5, 0.5])

    # Optimización en espacio adimensional [5]
    res = minimize(funcion_costo_escalada, x0, method="L-BFGS-B", bounds=bounds_01)

    # Retornar los parámetros convertidos a sus unidades físicas reales
    return x_a_param(res.x)


# =============================================================================
# BLOQUES 7 CORREGIDO: EJECUCIÓN PRINCIPAL SIN PIN ARTIFICIAL
# =============================================================================
if __name__ == "__main__":
    d = 0.020  # Espesor poroso [m]
    L_cav = 0.020  # Cavidad de aire posterior [m]
    x1, x2 = 0.100, 0.080  # Posiciones de micrófonos [m]
    freqs = np.linspace(100, 3500, 341)

    # IMPRESIONES DINÁMICAS (SE ADAPTAN AUTOMÁTICAMENTE AL CAMBIAR VARIABLES)
    print("=========================================================")
    print("1. FEM: 3 Micrófonos con Pared Rígida (L = 0 mm)...")
    print("=========================================================")
    # Se remueve Pin=Pin ya que la clase ahora asume una fuente unitaria de referencia
    sim_rig = Tubo3MicrofonosFEM(d=d, L_cav=0.0, x1=x1, x2=x2, h=2.5e-4)
    P1_r, P2_r, P3_r = (
        np.zeros(len(freqs), complex),
        np.zeros(len(freqs), complex),
        np.zeros(len(freqs), complex),
    )
    for i, f in enumerate(freqs):
        P1_r[i], P2_r[i], P3_r[i] = sim_rig.resolver_presiones(f, params_entrada)

    H12_r, R_r = obtener_H12_y_R(P1_r, P2_r, freqs, x1, x2)

    Zc_rigido, kc_rigido = calcular_Zc_kc_rigido(
        R_vec=R_r, P1_vec=P1_r, P3_rig_vec=P3_r, freqs=freqs, d=d, x1=x1
    )

    print("\n=========================================================")
    print(
        f"2. FEM: 3 Micrófonos con Cavidad (L = {L_cav * 1000:.1f} mm,"
        f" d = {d * 1000:.1f} mm)..."
    )
    print("=========================================================")

    sim_cav = Tubo3MicrofonosFEM(d=d, L_cav=L_cav, x1=x1, x2=x2, h=2.5e-4)
    P1_c, P2_c, P3_c = (
        np.zeros(len(freqs), complex),
        np.zeros(len(freqs), complex),
        np.zeros(len(freqs), complex),
    )
    for i, f in enumerate(freqs):
        P1_c[i], P2_c[i], P3_c[i] = sim_cav.resolver_presiones(f, params_entrada)

    H12_c, R_c = obtener_H12_y_R(P1_c, P2_c, freqs, x1, x2)

    Zc_cavidad, kc_cavidad = calcular_Zc_kc_cavidad(
        R_vec=R_c, P1_vec=P1_c, P3_cav_vec=P3_c, freqs=freqs, d=d, L_cav=L_cav, x1=x1
    )

    print("\n=========================================================")
    print("3. Fusión Espectral Sigmoide...")
    print("=========================================================")
    Zc_recuperada, kc_recuperada = fusionar_curvas_suave(
        freqs, Zc_cavidad, kc_cavidad, Zc_rigido, kc_rigido, f_cross=800.0
    )

    print("\n=========================================================")
    print("4. Caracterización Inversa por Optimización Adimensional...")
    print("=========================================================")
    p_rec = optimizar_5_parametros_jca(freqs, Zc_recuperada, kc_recuperada)

    # =========================================================================
    # 8. CÁLCULO DE ERRORES INDIVIDUALES Y GLOBALES
    # =========================================================================
    p_ori = np.array(
        [
            params_entrada["phi"],
            params_entrada["sigma"],
            params_entrada["alpha_inf"],
            params_entrada["Lambda_v"],
            params_entrada["Lambda_t"],
        ]
    )
    err_p = np.abs(p_rec - p_ori) / p_ori * 100.0

    rho_ex, K_ex = jca_properties(freqs, **params_entrada)
    Zc_exact = np.sqrt(rho_ex * K_ex)
    kc_exact = (2.0 * np.pi * freqs) * np.sqrt(rho_ex / K_ex)

    err_Zc_global = (
        np.linalg.norm(Zc_recuperada - Zc_exact) / np.linalg.norm(Zc_exact) * 100.0
    )
    err_kc_global = (
        np.linalg.norm(kc_recuperada - kc_exact) / np.linalg.norm(kc_exact) * 100.0
    )

    # =========================================================================
    # 9. IMPRESIÓN COMPLETA EN TERMINAL (STDOUT)
    # =========================================================================
    print("\n" + "=" * 74)
    print("      TABLA COMPARATIVA: PARÁMETROS ENTRADA VS. RECUPERADOS      ")
    print("=" * 74)
    print(
        f"Porosidad (phi)         : Entrada = {p_ori[0]:.4f}  | Recuperado ="
        f" {p_rec[0]:.4f}  | Error: {err_p[0]:.2e}%"
    )
    print(
        f"Resistividad (sigma)    : Entrada = {p_ori[1]:.1f}   | Recuperado ="
        f" {p_rec[1]:.1f}   | Error: {err_p[1]:.2e}%"
    )
    print(
        f"Tortuosidad (alpha_inf) : Entrada = {p_ori[2]:.4f}  | Recuperado ="
        f" {p_rec[2]:.4f}  | Error: {err_p[2]:.2e}%"
    )
    print(
        f"Long. Viscosa (Lambda_v): Entrada = {p_ori[3] * 1e6:.1f} um |"
        f" Recuperado = {p_rec[3] * 1e6:.1f} um | Error: {err_p[3]:.2e}%"
    )
    print(
        f"Long. Térmica (Lambda_t): Entrada = {p_ori[4] * 1e6:.1f} um |"
        f" Recuperado = {p_rec[4] * 1e6:.1f} um | Error: {err_p[4]:.2e}%"
    )
    print("=" * 74)
    print(f"Error Global Ajuste Curva Zc(w) : {err_Zc_global:.2e}%")
    print(f"Error Global Ajuste Curva kc(w) : {err_kc_global:.2e}%")
    print("=" * 74 + "\n")

    # =========================================================================
    # CONFIGURACIÓN GLOBAL DE ESTILO PARA TESIS
    # =========================================================================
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

    # =========================================================================
    # FIGURA 1: TABLA VISUAL DE PARÁMETROS EN MATPLOTLIB
    # =========================================================================
    fig1, ax_tab = plt.subplots(figsize=(11.5, 4.4), dpi=150)
    ax_tab.axis("tight")
    ax_tab.axis("off")

    tabla_data = [
        [
            "Porosidad ($\\phi$) [-]",
            f"{p_ori[0]:.4f}",
            f"{p_rec[0]:.4f}",
            f"{err_p[0]:.2e} %",
        ],
        [
            "Resistividad al flujo ($\\sigma$) [$\\mathrm{N\\cdot s/m^4}$]",
            f"{p_ori[1]:.1f}",
            f"{p_rec[1]:.1f}",
            f"{err_p[1]:.2e} %",
        ],
        [
            "Tortuosidad ($\\alpha_\\infty$) [-]",
            f"{p_ori[2]:.4f}",
            f"{p_rec[2]:.4f}",
            f"{err_p[2]:.2e} %",
        ],
        [
            "Long. característica viscosa ($\\Lambda_v$) [$\\mu$m]",
            f"{p_ori[3] * 1e6:.1f}",
            f"{p_rec[3] * 1e6:.1f}",
            f"{err_p[3]:.2e} %",
        ],
        [
            "Long. característica térmica ($\\Lambda_t$) [$\\mu$m]",
            f"{p_ori[4] * 1e6:.1f}",
            f"{p_rec[4] * 1e6:.1f}",
            f"{err_p[4]:.2e} %",
        ],
    ]
    columnas = [
        "Parámetro No Acústico",
        "Valor Entrada (Teórico)",
        "Valor Recuperado (FEM)",
        "Error Porcentual",
    ]

    table = ax_tab.table(
        cellText=tabla_data,
        colLabels=columnas,
        loc="center",
        cellLoc="center",
        colWidths=[0.38, 0.21, 0.22, 0.19],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11.5)
    table.scale(1.1, 2.0)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#bdc3c7")
        cell.set_linewidth(1.0)
        if row == 0:
            cell.set_facecolor("#1f4e78")
            cell.set_text_props(color="white", weight="bold", fontsize=12)
        else:
            cell.set_facecolor("#f4f6f7" if row % 2 == 0 else "#ffffff")
            if col == 0:
                cell.set_text_props(weight="bold")

    ax_tab.set_title(
        "RECONSTRUCCIÓN INVERSA JCA: TABLA COMPARATIVA DE PARÁMETROS",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    fig1.tight_layout()
    fig1.savefig("tabla_parametros_jca.png", dpi=300, bbox_inches="tight")
    fig1.savefig("tabla_parametros_jca.pdf", bbox_inches="tight")

    # =========================================================================
    # FIGURA 2: CURVAS Zc Y kc (LEYENDAS EN CENTER RIGHT EN AMBOS GRÁFICOS)
    # =========================================================================
    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), dpi=150)

    # -------------------------------------------------------------------------
    # Subplot 1: Impedancia Característica Zc(w)
    # -------------------------------------------------------------------------
    ax1_real = ax1
    ax1_imag = ax1.twinx()

    l1 = ax1_real.plot(
        freqs, np.real(Zc_exact), "k-", linewidth=3.0, label="Real (JCA Exacto)"
    )
    l2 = ax1_real.plot(
        freqs,
        np.real(Zc_recuperada),
        "r--",
        linewidth=2.5,
        label="Real (FEM Fusionado)",
    )
    ax1_real.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    ax1_real.set_ylabel(
        "$\\mathrm{Real}(Z_c)$ [Pa·s/m]",
        color="#b2182b",
        fontweight="bold",
        labelpad=8,
    )
    ax1_real.tick_params(axis="y", labelcolor="#b2182b", width=1.2, length=5)
    ax1_real.tick_params(axis="x", width=1.2, length=5)
    ax1_real.grid(True, linestyle="--", alpha=0.4)

    l3 = ax1_imag.plot(
        freqs,
        np.imag(Zc_exact),
        color="#444444",
        linestyle="-.",
        linewidth=2.8,
        label="Imag (JCA Exacto)",
    )
    l4 = ax1_imag.plot(
        freqs,
        np.imag(Zc_recuperada),
        "b--",
        linewidth=2.5,
        label="Imag (FEM Fusionado)",
    )
    ax1_imag.set_ylabel(
        "$\\mathrm{Imag}(Z_c)$ [Pa·s/m]",
        color="#004488",
        fontweight="bold",
        labelpad=8,
    )
    ax1_imag.tick_params(axis="y", labelcolor="#004488", width=1.2, length=5)

    lines_zc = l1 + l2 + l3 + l4
    labels_zc = [l.get_label() for l in lines_zc]
    ax1_real.legend(
        lines_zc,
        labels_zc,
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    ax1_real.set_title(
        f"Impedancia Característica $Z_c(\\omega)$\nError Global: {err_Zc_global:.2e}%",
        fontweight="bold",
        pad=10,
    )

    # -------------------------------------------------------------------------
    # Subplot 2: Número de Onda Complejo kc(w)
    # -------------------------------------------------------------------------
    ax2_real = ax2
    ax2_imag = ax2.twinx()

    lk1 = ax2_real.plot(
        freqs, np.real(kc_exact), "k-", linewidth=3.0, label="Real (JCA Exacto)"
    )
    lk2 = ax2_real.plot(
        freqs,
        np.real(kc_recuperada),
        "r--",
        linewidth=2.5,
        label="Real (FEM Fusionado)",
    )
    ax2_real.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    ax2_real.set_ylabel(
        "$\\mathrm{Real}(k_c)$ [rad/m]",
        color="#b2182b",
        fontweight="bold",
        labelpad=8,
    )
    ax2_real.tick_params(axis="y", labelcolor="#b2182b", width=1.2, length=5)
    ax2_real.tick_params(axis="x", width=1.2, length=5)
    ax2_real.grid(True, linestyle="--", alpha=0.4)

    lk3 = ax2_imag.plot(
        freqs,
        np.imag(kc_exact),
        color="#444444",
        linestyle="-.",
        linewidth=2.8,
        label="Imag (JCA Exacto)",
    )
    lk4 = ax2_imag.plot(
        freqs,
        np.imag(kc_recuperada),
        "b--",
        linewidth=2.5,
        label="Imag (FEM Fusionado)",
    )
    ax2_imag.set_ylabel(
        "$\\mathrm{Imag}(k_c)$ [Np/m]",
        color="#004488",
        fontweight="bold",
        labelpad=8,
    )
    ax2_imag.tick_params(axis="y", labelcolor="#004488", width=1.2, length=5)

    lines_kc = lk1 + lk2 + lk3 + lk4
    labels_kc = [l.get_label() for l in lines_kc]
    ax2_real.legend(
        lines_kc,
        labels_kc,
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    ax2_real.set_title(
        f"Número de Onda Complejo $k_c(\\omega)$\nError Global: {err_kc_global:.2e}%",
        fontweight="bold",
        pad=10,
    )

    fig2.suptitle(
        "GEMELO NUMÉRICO JCA: RECONSTRUCCIÓN DE $Z_c(\\omega)$ Y $k_c(\\omega)$",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    fig2.tight_layout(rect=[0, 0, 1, 0.93])
    fig2.savefig("reconstruccion_jca_curvas.png", dpi=300, bbox_inches="tight")
    fig2.savefig("reconstruccion_jca_curvas.pdf", bbox_inches="tight")
    plt.show()
