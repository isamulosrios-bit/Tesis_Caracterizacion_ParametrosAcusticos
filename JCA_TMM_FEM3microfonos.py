import matplotlib.pyplot as plt
import numpy as np
import ufl
from dolfinx import fem, geometry, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from petsc4py import PETSc

# =============================================================================
# 1. PARÁMETROS FÍSICOS Y MODELO JCA
# =============================================================================
RHO0 = 1.225  # Densidad del aire (kg/m3)
C0 = 343.0  # Velocidad del sonido (m/s)
Z0 = RHO0 * C0  # Impedancia característica del aire
P0 = 101325.0  # Presión atmosférica (Pa)
GAMMA = 1.40  # Coeficiente adiabático
PR = 0.71  # Número de Prandtl
ETA = 1.81e-5  # Viscosidad dinámica (Pa s)


def jca_properties(f, phi, sigma, alpha_inf, Lambda_v, Lambda_t):
    """Calcula rho_eq(w) y K_eq(w) según el modelo de Johnson-Champoux-Allard."""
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
# 2. CLASE SIMULACIÓN FEM (DOLFINx) - 3 MICRÓFONOS (L = 0)
# =============================================================================
class Tubo3MicrofonosFEM:
    def __init__(self, d, x1, x2, L_tubo=0.12, h=2.5e-4, Pin=1.0, degree=2):
        self.d = d
        self.x1, self.x2 = x1, x2
        self.L_tubo = L_tubo
        self.Pin = Pin
        x_min, x_max = -L_tubo, d
        N = int(round((x_max - x_min) / h))
        self.msh = mesh.create_interval(MPI.COMM_SELF, N, [x_min, x_max])
        xs_coords = self.msh.geometry.x[:, 0]
        for xc in (-x1, -x2, 0.0, d):
            assert np.min(np.abs(xs_coords - xc)) < 1e-9, (
                f"El punto x={xc} no coincide con un nodo."
            )
        make_space = getattr(fem, "functionspace", None) or fem.FunctionSpace
        V0 = make_space(self.msh, ("DG", 0))
        xc_cells = V0.tabulate_dof_coordinates()[:, 0]
        self.mask_poroso = (xc_cells > 0.0) & (xc_cells < d)
        self.rho_f = fem.Function(V0)
        self.K_f = fem.Function(V0)
        V = make_space(self.msh, ("Lagrange", degree))
        P, q = ufl.TrialFunction(V), ufl.TestFunction(V)
        fdim = self.msh.topology.dim - 1
        izq = np.where(np.isclose(xs_coords, x_min))[0].astype(np.int32)
        der = np.where(np.isclose(xs_coords, x_max))[0].astype(np.int32)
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
        a = (
            (1.0 / self.rho_f) * ufl.inner(ufl.grad(P), ufl.grad(q)) * dx
            - (self.c_w2 / self.K_f) * ufl.inner(P, q) * dx
            + self.c_rad * ufl.inner(P, q) * ds(1)
        )
        Lf = self.c_src * ufl.inner(S(1.0), q) * ds(1)
        opts = {"ksp_type": "preonly", "pc_type": "lu"}
        try:
            self.problem = LinearProblem(
                a,
                Lf,
                bcs=[],
                petsc_options=opts,
                petsc_options_prefix="tubo3mic_",
            )
        except TypeError:
            self.problem = LinearProblem(a, Lf, bcs=[], petsc_options=opts)
        self.pts = np.array(
            [[-x1, 0.0, 0.0], [-x2, 0.0, 0.0], [d - 1e-7, 0.0, 0.0]],
            dtype=np.float64,
        )
        tree = geometry.bb_tree(self.msh, self.msh.topology.dim)
        cand = geometry.compute_collisions_points(tree, self.pts)
        coll = geometry.compute_colliding_cells(self.msh, cand, self.pts)
        cell_list = []
        for i in range(3):
            links = coll.links(i)
            cell_list.append(links[0])
        self.cells = np.array(cell_list, dtype=np.int32)

    def resolver_presiones(self, f, params_jca):
        w = 2.0 * np.pi * f
        k0 = w / C0
        rho_eq, K_eq = jca_properties(f, **params_jca)
        self.rho_f.x.array[:] = np.where(self.mask_poroso, rho_eq, RHO0)
        self.K_f.x.array[:] = np.where(self.mask_poroso, K_eq, RHO0 * C0**2)
        self.c_w2.value = w**2
        self.c_rad.value = 1j * k0 / RHO0
        self.c_src.value = 2.0j * k0 * (self.Pin * np.exp(1j * k0 * self.L_tubo)) / RHO0
        uh = self.problem.solve()
        presiones = uh.eval(self.pts, self.cells)[:, 0]
        return presiones[0], presiones[1], presiones[2]


# =============================================================================
# 3. CARACTERIZACIÓN INVERSA Y PROCESAMIENTO
# =============================================================================
if __name__ == "__main__":
    # PARÁMETROS MACROSCÓPICOS ACTUALIZADOS: ESPUMA BASOTECT G+ (MELAMINA)
    params = {
        "phi": 0.994,  # Porosidad media
        "sigma": 10934.0,  # Resistencia específica al flujo
        "alpha_inf": 1.04,  # Tortuosidad
        "Lambda_v": 92e-6,  # Longitud característica viscosa
        "Lambda_t": 197e-6,  # Longitud característica térmica
    }
    d, x1, x2, Pin = 0.020, 0.100, 0.080, 1.0
    s = x1 - x2
    freqs = np.linspace(100, 3500, 341)
    Zc_rec = np.zeros(len(freqs), dtype=complex)
    P3_vec = np.zeros(len(freqs), dtype=complex)
    R_vec = np.zeros(len(freqs), dtype=complex)
    sim = Tubo3MicrofonosFEM(d=d, x1=x1, x2=x2, h=2.5e-4, Pin=Pin, degree=2)
    print("Ejecutando simulación FEM de 3 micrófonos (Basotect G+)...")
    for i, f in enumerate(freqs):
        w = 2.0 * np.pi * f
        k0 = w / C0
        P1, P2, P3 = sim.resolver_presiones(f, params)
        P3_vec[i] = P3
        H12 = P2 / P1
        R = ((H12 - np.exp(-1j * k0 * s)) / (np.exp(1j * k0 * s) - H12)) * np.exp(
            2j * k0 * x1
        )
        R_vec[i] = R
        radicando = (1.0 + R) ** 2 - (P3 / Pin) ** 2
        Zc_i = Z0 * np.sqrt(radicando) / (1.0 - R)
        if np.real(Zc_i) < 0:
            Zc_i = -Zc_i
        Zc_rec[i] = Zc_i
    X_vec = Pin * ((1.0 + R_vec) + (Zc_rec / Z0) * (1.0 - R_vec)) / P3_vec
    Re_kc = np.unwrap(np.angle(X_vec)) / d
    Im_kc = -np.log(np.abs(X_vec)) / d
    kc_rec = Re_kc + 1j * Im_kc
    rho_eq_ex, K_eq_ex = jca_properties(freqs, **params)
    Zc_exact = np.sqrt(rho_eq_ex * K_eq_ex)
    kc_exact = (2.0 * np.pi * freqs) * np.sqrt(rho_eq_ex / K_eq_ex)

    # Cálculo exacto de los errores globales
    err_Zc = np.linalg.norm(Zc_rec - Zc_exact) / np.linalg.norm(Zc_exact) * 100
    err_kc = np.linalg.norm(kc_rec - kc_exact) / np.linalg.norm(kc_exact) * 100

    print(f"Error Global Zc : {err_Zc:.4e} %")
    print(f"Error Global kc : {err_kc:.4e} %")
    print("Simulación finalizada con éxito.")

    # =============================================================================
    # 4. GENERACIÓN DEL GRÁFICO DE ALTA CALIDAD PARA TESIS (300 DPI + PDF)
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

    fig, (ax_Zc, ax_kc) = plt.subplots(1, 2, figsize=(16, 6.8), dpi=150)

    # ------------------ GRÁFICO IZQUIERDO: Zc(w) unificado ------------------
    line1 = ax_Zc.plot(
        freqs, np.real(Zc_exact), "k-", linewidth=3.0, label="Real - JCA Exacto"
    )
    line2 = ax_Zc.plot(freqs, np.real(Zc_rec), "r--", linewidth=2.5, label="Real - FEM")
    ax_Zc.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    ax_Zc.set_ylabel(
        "$\\mathrm{Real}(Z_c)$ [Pa·s/m]",
        color="black",
        fontweight="bold",
        labelpad=8,
    )
    ax_Zc.tick_params(axis="both", width=1.2, length=5)
    ax_Zc.grid(True, linestyle="--", alpha=0.4)

    ax_Zc_imag = ax_Zc.twinx()
    line3 = ax_Zc_imag.plot(
        freqs,
        np.imag(Zc_exact),
        color="#1b7837",
        linestyle="-",
        linewidth=3.0,
        label="Imag - JCA Exacto",
    )
    line4 = ax_Zc_imag.plot(
        freqs, np.imag(Zc_rec), "b--", linewidth=2.5, label="Imag - FEM"
    )
    ax_Zc_imag.set_ylabel(
        "$\\mathrm{Imag}(Z_c)$ [Pa·s/m]",
        color="#1b7837",
        fontweight="bold",
        labelpad=8,
    )
    ax_Zc_imag.tick_params(axis="y", labelcolor="#1b7837", width=1.2, length=5)

    lines_Zc = line1 + line2 + line3 + line4
    labels_Zc = [l.get_label() for l in lines_Zc]
    ax_Zc.legend(
        lines_Zc,
        labels_Zc,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    ax_Zc.set_title(
        f"Impedancia Característica $Z_c(\\omega)$\nError Global: {err_Zc:.4e}%",
        fontweight="bold",
        pad=10,
    )

    # ------------------ GRÁFICO DERECHO: kc(w) unificado ------------------
    line5 = ax_kc.plot(
        freqs,
        np.real(kc_exact),
        "k-",
        linewidth=3.0,
        label="Real ($\\beta$) - JCA Exacto",
    )
    line6 = ax_kc.plot(
        freqs,
        np.real(kc_rec),
        "r--",
        linewidth=2.5,
        label="Real ($\\beta$) - FEM",
    )
    ax_kc.set_xlabel("Frecuencia [Hz]", fontweight="bold", labelpad=8)
    ax_kc.set_ylabel(
        "$\\mathrm{Real}(k_c)$ [rad/m]",
        color="black",
        fontweight="bold",
        labelpad=8,
    )
    ax_kc.tick_params(axis="both", width=1.2, length=5)
    ax_kc.grid(True, linestyle="--", alpha=0.4)

    ax_kc_imag = ax_kc.twinx()
    line7 = ax_kc_imag.plot(
        freqs,
        np.imag(kc_exact),
        color="#1b7837",
        linestyle="-",
        linewidth=3.0,
        label="Imag ($\\alpha$) - JCA Exacto",
    )
    line8 = ax_kc_imag.plot(
        freqs,
        np.imag(kc_rec),
        "b--",
        linewidth=2.5,
        label="Imag ($\\alpha$) - FEM",
    )
    ax_kc_imag.set_ylabel(
        "$\\mathrm{Imag}(k_c)$ [Np/m]",
        color="#1b7837",
        fontweight="bold",
        labelpad=8,
    )
    ax_kc_imag.tick_params(axis="y", labelcolor="#1b7837", width=1.2, length=5)

    lines_kc = line5 + line6 + line7 + line8
    labels_kc = [l.get_label() for l in lines_kc]
    ax_kc.legend(
        lines_kc,
        labels_kc,
        loc="center right",
        frameon=True,
        facecolor="white",
        edgecolor="gray",
        framealpha=0.95,
    )
    ax_kc.set_title(
        f"Número de Onda Complejo $k_c(\\omega)$\nError Global: {err_kc:.4e}%",
        fontweight="bold",
        pad=10,
    )

    # TÍTULO ACÚSTICO FORMAL UNIFICADO
    fig.suptitle(
        "Caracterización Inversa por Método de 3 Micrófonos con Terminación Rígida\n"
        "Validación Numérica FEM vs. Modelo Teórico JCA (Espuma Basotect G+)",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig("validacion_3mic_doble_eje.png", dpi=300, bbox_inches="tight")
    plt.savefig("validacion_3mic_doble_eje.pdf", bbox_inches="tight")
    plt.show()
