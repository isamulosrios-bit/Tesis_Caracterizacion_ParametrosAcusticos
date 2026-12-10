import matplotlib.pyplot as plt
import numpy as np
import ufl
from dolfinx import fem, geometry, mesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
from petsc4py import PETSc

# =============================================================================
# 1. PARÁMETROS FÍSICOS Y MODELO JCA (Espuma Basotect G+)
# =============================================================================
RHO0 = 1.21  # Densidad del aire (kg/m3)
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
# 2. CLASE SIMULACIÓN FEM (DOLFINx) - 2 MICRÓFONOS CON CAVIDAD VARIABLE
# =============================================================================
class Tubo2MicrofonosCavidadFEM:
    def __init__(self, d, L_cav, x1, x2, L_tubo=0.12, h=2.5e-4, Pin=1.0, degree=2):
        self.d = d
        self.L_cav = L_cav
        self.x1, self.x2 = x1, x2
        self.L_tubo = L_tubo
        self.Pin = Pin

        # Dominio 1D: [-L_tubo, d + L_cav]
        x_min, x_max = -L_tubo, d + L_cav
        N = int(round((x_max - x_min) / h))
        self.msh = mesh.create_interval(MPI.COMM_SELF, N, [x_min, x_max])

        # Verificación nodal exacta
        xs_coords = self.msh.geometry.x[:, 0]
        for xc in (-x1, -x2, 0.0, d, d + L_cav):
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

        # FIX 1: Localización 1D directa de nodos de frontera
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
                petsc_options_prefix="tubo2mic_utsuno_",
            )
        except TypeError:
            self.problem = LinearProblem(a, Lf, bcs=[], petsc_options=opts)

        # Coordenadas de micrófonos M1 (-x1) y M2 (-x2)
        self.pts = np.array([[-x1, 0.0, 0.0], [-x2, 0.0, 0.0]], dtype=np.float64)

        tree = geometry.bb_tree(self.msh, self.msh.topology.dim)
        cand = geometry.compute_collisions_points(tree, self.pts)
        coll = geometry.compute_colliding_cells(self.msh, cand, self.pts)

        # FIX 2: Arreglo 1D de celdas (ndim = 1) compatible con uh.eval
        cell_list = []
        for i in range(2):
            cell_list.append(coll.links(i)[0])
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

        # Evaluación simultánea de P1 y P2
        presiones = uh.eval(self.pts, self.cells)[:, 0]
        return presiones[0], presiones[1]


# =============================================================================
# 3. CARACTERIZACIÓN INVERSA POR MÉTODO DE DOS CAVIDADES (UTSUNO ET AL., 1989)
# =============================================================================
if __name__ == "__main__":
    # Parámetros macroscópicos: Espuma Basotect G+
    params = {
        "phi": 0.9838,  # Porosidad media (98.38%)
        "sigma": 12200.0,  # Resistencia al flujo (12200 N s / m^4)
        "alpha_inf": 1.06,  # Tortuosidad (1.06)
        "Lambda_v": 91e-6,  # Longitud característica viscosa (91 um)
        "Lambda_t": 190e-6,  # Longitud característica térmica (190 um)
    }

    d = 0.020  # Espesor muestra = 20 mm
    L1 = 0.015  # Cavidad 1 = 15 mm
    L2 = 0.030  # Cavidad 2 = 30 mm
    x1, x2, Pin = 0.100, 0.080, 1.0
    s = x1 - x2
    freqs = np.linspace(100, 3500, 341)

    Zc_rec = np.zeros(len(freqs), dtype=complex)
    X_vec = np.zeros(len(freqs), dtype=complex)

    sim1 = Tubo2MicrofonosCavidadFEM(
        d=d, L_cav=L1, x1=x1, x2=x2, h=2.5e-4, Pin=Pin, degree=2
    )
    sim2 = Tubo2MicrofonosCavidadFEM(
        d=d, L_cav=L2, x1=x1, x2=x2, h=2.5e-4, Pin=Pin, degree=2
    )

    print("Ejecutando caracterización por Método de Dos Cavidades (Utsuno)...")
    for i, f in enumerate(freqs):
        w = 2.0 * np.pi * f
        k0 = w / C0

        # Impedancias analíticas monocapa de las cavidades traseras
        Z1 = -1j * Z0 * (1.0 / np.tan(k0 * L1))
        Z2 = -1j * Z0 * (1.0 / np.tan(k0 * L2))

        # Ensayo 1 (Cavidad L1)
        P1_1, P2_1 = sim1.resolver_presiones(f, params)
        H12_1 = P2_1 / P1_1
        R1 = ((H12_1 - np.exp(-1j * k0 * s)) / (np.exp(1j * k0 * s) - H12_1)) * np.exp(
            2j * k0 * x1
        )
        Zs1 = Z0 * ((1.0 + R1) / (1.0 - R1))

        # Ensayo 2 (Cavidad L2)
        P1_2, P2_2 = sim2.resolver_presiones(f, params)
        H12_2 = P2_2 / P1_2
        R2 = ((H12_2 - np.exp(-1j * k0 * s)) / (np.exp(1j * k0 * s) - H12_2)) * np.exp(
            2j * k0 * x1
        )
        Zs2 = Z0 * ((1.0 + R2) / (1.0 - R2))

        # Impedancia característica Zc(w) de Utsuno
        num_Zc = Zs1 * Zs2 * (Z1 - Z2) - Z1 * Z2 * (Zs1 - Zs2)
        den_Zc = (Z1 - Z2) - (Zs1 - Zs2)
        Zc_i = np.sqrt(num_Zc / den_Zc)
        if np.real(Zc_i) < 0:
            Zc_i = -Zc_i
        Zc_rec[i] = Zc_i

        # Argumento complejo X(w) de Utsuno
        X_vec[i] = ((Zs1 + Zc_i) / (Zs1 - Zc_i)) * ((Z1 - Zc_i) / (Z1 + Zc_i))

    # FIX 3: Número de onda kc(w) oficial y exacto de Utsuno (división por 2d y signo correcto)
    Re_kc = np.unwrap(np.angle(X_vec)) / (2.0 * d)
    Im_kc = -np.log(np.abs(X_vec)) / (2.0 * d)
    kc_rec = Re_kc + 1j * Im_kc

    # Modelo analítico JCA de referencia
    rho_eq_ex, K_eq_ex = jca_properties(freqs, **params)
    Zc_exact = np.sqrt(rho_eq_ex * K_eq_ex)
    kc_exact = (2.0 * np.pi * freqs) * np.sqrt(rho_eq_ex / K_eq_ex)

    # Errores relativos globales
    err_Zc = np.linalg.norm(Zc_rec - Zc_exact) / np.linalg.norm(Zc_exact) * 100
    err_kc = np.linalg.norm(kc_rec - kc_exact) / np.linalg.norm(kc_exact) * 100

    print("\n¡Simulación de Utsuno completada con éxito!")
    print(f"Error Relativo Global Zc (Utsuno vs JCA): {err_Zc:.4e} %")
    print(f"Error Relativo Global kc (Utsuno vs JCA): {err_kc:.4e} %")

    # =============================================================================
    # 4. GENERACIÓN DEL GRÁFICO COMPACTO EN UNA SOLA FILA
    # =============================================================================
    plt.rcParams.update({"font.size": 10, "font.family": "serif"})
    fig, (ax_Zc, ax_kc) = plt.subplots(1, 2, figsize=(13, 5))

    # ------------------ GRÁFICO IZQUIERDO: Zc(w) ------------------
    line1 = ax_Zc.plot(
        freqs, np.real(Zc_exact), "k-", linewidth=2.5, label="Real - JCA Exacto"
    )
    line2 = ax_Zc.plot(freqs, np.real(Zc_rec), "r--", linewidth=1.5, label="Real - FEM")
    ax_Zc.set_xlabel("Frecuencia [Hz]")
    ax_Zc.set_ylabel("$\\mathrm{Real}(Z_c)$ [Pa s / m]")
    ax_Zc.grid(True, linestyle=":")

    ax_Zc_imag = ax_Zc.twinx()
    line3 = ax_Zc_imag.plot(
        freqs, np.imag(Zc_exact), "g-", linewidth=2.5, label="Imag - JCA Exacto"
    )
    line4 = ax_Zc_imag.plot(
        freqs, np.imag(Zc_rec), "b--", linewidth=1.5, label="Imag - FEM"
    )
    ax_Zc_imag.set_ylabel("$\\mathrm{Imag}(Z_c)$ [Pa s / m]")

    lines_Zc = line1 + line2 + line3 + line4
    labels_Zc = [l.get_label() for l in lines_Zc]
    ax_Zc.legend(lines_Zc, labels_Zc, loc="lower right")
    ax_Zc.set_title(
        f"Impedancia Característica $Z_c(\\omega)$\nError Global: {err_Zc:.4e}%"
    )

    # ------------------ GRÁFICO DERECHO: kc(w) ------------------
    line5 = ax_kc.plot(
        freqs,
        np.real(kc_exact),
        "k-",
        linewidth=2.5,
        label="Real ($\\beta$) - JCA Exacto",
    )
    line6 = ax_kc.plot(
        freqs, np.real(kc_rec), "r--", linewidth=1.5, label="Real ($\\beta$) - FEM"
    )
    ax_kc.set_xlabel("Frecuencia [Hz]")
    ax_kc.set_ylabel(r"$\mathrm{Real}(k_c)$ [rad / m]")
    ax_kc.grid(True, linestyle=":")

    ax_kc_imag = ax_kc.twinx()
    line7 = ax_kc_imag.plot(
        freqs,
        np.imag(kc_exact),
        "g-",
        linewidth=2.5,
        label="Imag ($\\alpha$) - JCA Exacto",
    )
    line8 = ax_kc_imag.plot(
        freqs, np.imag(kc_rec), "b--", linewidth=1.5, label="Imag ($\\alpha$) - FEM"
    )
    ax_kc_imag.set_ylabel(r"$\mathrm{Imag}(k_c)$ [np / m]")

    lines_kc = line5 + line6 + line7 + line8
    labels_kc = [l.get_label() for l in lines_kc]
    ax_kc.legend(lines_kc, labels_kc, loc="center right")
    ax_kc.set_title(
        f"Número de Onda Complejo $k_c(\\omega)$\nError Global: {err_kc:.4e}%"
    )

    plt.suptitle(
        "Caracterización Inversa por Método de Dos Cavidades (Utsuno) con 2 Micrófonos\n"
        "Validación Numérica FEM vs. Modelo Teórico JCA (Espuma Basotect G+)\n",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.show()
