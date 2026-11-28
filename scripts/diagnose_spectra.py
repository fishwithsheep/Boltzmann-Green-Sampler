"""
SpectraL1 diagnostic / inspection script (standalone).

This is NOT the production computation script.  It is an independent tool that,
given synthetic VSS data, trains the Method-2 LEVEL 1 model

    b(q, theta) = b0(q) h(q, theta),

and visualizes *how well the fit reproduces the data*: the eigenvalues
lambda_l(q), the kernel b(q,theta) / its theta-derivative, and the differential
cross-section sigma(q,theta).  Use it to eyeball fit quality and diagnostics.

For the actual downstream computation used later by the normalizing-flow (NF)
pipeline, see ``spectra_l1.py`` instead.

Suggested report items after running:
    1. log_level1_sigma_ridge_eta.txt
    2. method2_level1_sigma_ridge_eta_result.png
    3. method2_level1_sigma_ridge_eta_diagnostics.png
    4. relative error table, especially q=0.05 and q=0.1
    5. lambda_abs vs lambda_signed and monotonicity violation counts
    6. correction range / correction heatmap
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import eval_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spectra_l1_model import CollisionKernelMethod2Level1
from sample import VSSModel
from seeding import set_global_seed

try:
    import torch
    from analytic_green import lambda_l as theoretical_lambda_l
except Exception:
    torch = None
    theoretical_lambda_l = None


class Tee:
    def __init__(self, filepath):
        self.file = open(filepath, 'w', encoding='utf-8')
        self.stdout = sys.stdout
    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    def write_log(self, data):
        self.file.write(data)
    def close(self):
        self.file.close()


# ============================================================
# Synthetic VSS data
# ============================================================

def generate_synthetic_data(Q, q_min, alpha_true, beta_true, N_angle, N_sigma, seed=10,
                            angle_noise=0.0, sigma_noise=0.0, q_noise=0.0):
    """Draw synthetic VSS training data.

    Delegates to the single source of truth ``sample.VSSModel`` (C = 1/(4 pi))
    instead of re-implementing the VSS sampling here, so the diagnostic data is
    guaranteed identical to what ``spectra_l1.py`` trains on.
    """
    return VSSModel(alpha_true, beta_true).sample(
        Q, q_min, N_angle, N_sigma, seed=seed,
        angle_noise=angle_noise, sigma_noise=sigma_noise, q_noise=q_noise,
    )


def vss_true_b(q, theta, alpha, beta):
    q = np.asarray(q, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    return (q ** ((alpha - 1) / 2.0)
            * (np.cos(theta / 2.0)) ** ((beta + 2) / 2.0)
            / np.sqrt(np.pi))


def vss_true_b_theta(q, theta, alpha, beta):
    q = np.asarray(q, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    return (q ** ((alpha - 1) / 2.0)
            * ((beta + 2) / 2.0)
            * (np.cos(theta / 2.0)) ** (beta / 2.0)
            * (-np.sin(theta / 2.0) / 2.0)
            / np.sqrt(np.pi))


def theory_lambda_values(q_values, L, alpha_true, beta_true):
    q_values = np.asarray(q_values, dtype=np.float64)
    out = np.zeros((len(q_values), L + 1), dtype=np.float64)
    if theoretical_lambda_l is not None and torch is not None:
        para_true = torch.tensor([[alpha_true, beta_true]], dtype=torch.float64)
        q_torch = torch.tensor(q_values, dtype=torch.float64).unsqueeze(1)
        for l in range(L + 1):
            out[:, l] = theoretical_lambda_l(l, q_torch, para_true).squeeze().numpy()
        return out

    # Fallback numerical VSS formula:
    # lambda_l(q)=q^alpha * (1 - E[P_l(eta)]),
    # eta density = (beta+2)/4 * ((1+eta)/2)^{beta/2} on [-1,1].
    xi, wi = np.polynomial.legendre.leggauss(600)
    density = (beta_true + 2.0) / 4.0 * ((1.0 + xi) / 2.0) ** (beta_true / 2.0)
    for l in range(L + 1):
        EP = np.sum(eval_legendre(l, xi) * density * wi)
        out[:, l] = (q_values ** alpha_true) * (1.0 - EP)
    return out


def fitted_lambda_limit(model, q_values, n_theta=800):
    """Limit of lambda_l(q) as l -> infinity, equal to q * sigma_total(q).

    lambda_l(q) = 2 pi q b0(q)^2 int h |h_theta| (1 - P_l) dtheta, so the
    l -> infinity limit drops the P_l term:
        lim = 2 pi q b0(q)^2 int h |h_theta| dtheta = q sigma_total(q).
    The same Gauss-Legendre rule as compute_lambda is used so that
    lambda_l - lim cancels the common integral exactly.
    """
    q_values = np.asarray(q_values, dtype=np.float64).ravel()
    xi, wi = np.polynomial.legendre.leggauss(n_theta)
    theta_pts = 0.5 * np.pi * (xi + 1.0)
    wtheta = 0.5 * np.pi * wi
    out = np.zeros_like(q_values)
    b0_sq = model.compute_b0(q_values) ** 2
    for i, qi in enumerate(q_values):
        q_arr = np.full_like(theta_pts, qi)
        h = model.compute_h(q_arr, theta_pts)
        ht = model.compute_h_theta(q_arr, theta_pts)
        w = np.maximum(h, 0.0) * np.abs(ht)
        out[i] = 2.0 * np.pi * qi * b0_sq[i] * np.sum(w * wtheta)
    return out


# ============================================================
# Main
# ============================================================

def main():
    set_global_seed(10)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    # Inspection-only output folder: it exists purely to eyeball the fit quality
    # (eigenvalues / b / sigma). It is NOT consumed by NF training -- for that,
    # run spectra_l1.py, which writes the persisted <timestamp>_<opt-name>_NF dir.
    save_dir = Path(__file__).resolve().parent.parent / 'experiments' / f'spectra_l1_diagnose_{timestamp}'
    save_dir.mkdir(parents=True, exist_ok=True)
    tee = Tee(save_dir / 'log_level1_sigma_ridge_eta.txt')
    sys.stdout = tee
    try:
        _run(save_dir)
    finally:
        sys.stdout = tee.stdout
        tee.close()
        print(f"日志已保存: {save_dir / 'log_level1_sigma_ridge_eta.txt'}")
        print(f"[fit-inspection only] 该目录仅用于查看拟合效果，不供 NF 使用: {save_dir}")


def _run(save_dir: Path):
    print("=" * 60)
    print("Method 2 LEVEL 1 with cross-section ridge regularization")
    print("[fit-inspection only] eyeball the eigenvalue / b / sigma fit quality;")
    print("this folder is NOT the NF artifact directory (see spectra_l1.py).")
    print("=" * 60)

    # --- problem setup ---
    Q = 10.0
    q_min = 0.05
    alpha_true = 1.0
    beta_true = 2
    N_angle = 100000
    N_sigma = 100000
    seed = 10
    angle_noise = 0.01
    sigma_noise = 0.02
    q_noise = 0.01

    # --- model capacity ---
    K = 4
    n_scale_basis = 10
    n_shape_basis = 5  # weak q-dependent correction. Keep small at first.

    # --- regularization hyperparameters ---
    # Main ridge-type regularizer:
    # mean square of b * (partial b / partial theta) / sin(theta).
    # Set alpha_smooth=0 to replace the previous first-derivative penalty.
    alpha_smooth = 0.0
    alpha_smooth2 = 0.0
    alpha_sigma_ridge = 1e-2
    sigma_ridge_mode = 'normalized'       # 'raw' follows the mentor's formula; 'normalized' removes b0(q)^4
    sigma_ridge_q_measure = 'uniform_q'  # q averaging: 'uniform_q' or 'log_q'
    sigma_ridge_measure = 'eta'       # angular averaging: 'eta' (recommended) or 'theta'
    theta_sigma_eps = 0.01         # regularizer and plots avoid the singular endpoints
    #* delta_pos = 50.0
    delta_pos = 0.0
    #* gamma_mono = 300.0
    gamma_mono = 0.0
    #* eta_valid = 100.0
    eta_valid = 0.0
    alpha_q = 5e+0
    #* alpha_amp = 1e-2
    alpha_amp = 0

    # --- optimizer ---
    n_iter_base = 1000
    n_iter_corr = 2000
    grad_clip = None
    ftol = 1e-12

    print("\nHyperparameters:")
    print(f"  q_min={q_min}, Q={Q}, alpha_true={alpha_true}, beta_true={beta_true}")
    print(f"  K={K}, n_scale_basis={n_scale_basis}, n_shape_basis={n_shape_basis}")
    print(f"  alpha_smooth={alpha_smooth}, alpha_smooth2={alpha_smooth2}")
    print(f"  alpha_sigma_ridge={alpha_sigma_ridge}, sigma_ridge_mode={sigma_ridge_mode}, "
          f"sigma_ridge_q_measure={sigma_ridge_q_measure}, sigma_ridge_measure={sigma_ridge_measure}, theta_sigma_eps={theta_sigma_eps}")
    print(f"  delta_pos={delta_pos}, gamma_mono={gamma_mono}, eta_valid={eta_valid}")
    print(f"  alpha_q={alpha_q}, alpha_amp={alpha_amp}")
    print(f"  n_iter_base={n_iter_base}, n_iter_corr={n_iter_corr}, grad_clip={grad_clip}, ftol={ftol}")
    print(f"  noise: angle_noise={angle_noise}, sigma_noise={sigma_noise}, q_noise={q_noise}")

    print("\nGenerating synthetic data...")
    q_angle, theta, q_sigma, sigma_total = generate_synthetic_data(
        Q, q_min, alpha_true, beta_true, N_angle, N_sigma, seed=seed,
        angle_noise=angle_noise, sigma_noise=sigma_noise, q_noise=q_noise,
    )

    print("\nTraining LEVEL 1 model...")
    model = CollisionKernelMethod2Level1(
        Q=Q, q_min=q_min, K=K,
        n_scale_basis=n_scale_basis,
        n_shape_basis=n_shape_basis,
        n_quad_u=80,
        n_quad_theta=220,
        theta_sigma_eps=theta_sigma_eps,
    )
    result = model.fit(
        q_angle, theta, q_sigma, sigma_total,
        alpha_smooth=alpha_smooth,
        alpha_smooth2=alpha_smooth2,
        alpha_sigma_ridge=alpha_sigma_ridge,
        sigma_ridge_mode=sigma_ridge_mode,
        sigma_ridge_q_measure=sigma_ridge_q_measure,
        sigma_ridge_measure=sigma_ridge_measure,
        delta_pos=delta_pos,
        gamma_mono=gamma_mono,
        eta_valid=eta_valid,
        alpha_q=alpha_q,
        alpha_amp=alpha_amp,
        n_iter_base=n_iter_base,
        n_iter_corr=n_iter_corr,
        log_every=10,
        grad_clip=grad_clip,
        ftol=ftol,
        fit_base=True,
    )
    corr_result = result['correction_result']
    if not corr_result.success:
        print(f"\nLEVEL 1 correction did not fully converge: nit={corr_result.nit}, message={corr_result.message}")

    d0 = model.get_base_shape_coefficients()
    D = model.get_correction_coefficients()
    a = model.get_scale_coefficients()
    sys.stdout.write_log(f"\nbase shape coefficients d0 shape={d0.shape}\n{d0}\n")
    sys.stdout.write_log(f"\ncorrection coefficients D shape={D.shape}\n{D}\n")
    sys.stdout.write_log(f"\nscale coefficients a shape={a.shape}\n{a}\n")

    # ============================================================
    # Eigenvalue table
    # ============================================================
    L = 5
    q_eval = np.array([0.05, 0.1, 0.2, 1.0, 2.0, 5.0, 10.0])
    lambdas_abs, lambdas_signed, n_mono_viol = model.compute_lambda(q_eval, L=L, n_theta=600)
    lambda_theo = theory_lambda_values(q_eval, L, alpha_true, beta_true)

    print("\n" + "=" * 60)
    print("Eigenvalues")
    print("=" * 60)
    print(f"q = {q_eval}")
    print("\nFitted lambda_l(q) [abs]:")
    print(f"{'l':>3s}", end="")
    for qv in q_eval:
        print(f"  q={qv:.2f} ", end="")
    print()
    for l in range(L + 1):
        print(f"l={l:<2d}", end="")
        for j in range(len(q_eval)):
            print(f"  {lambdas_abs[j, l]:>8.5f}", end="")
        print()

    print("\nFitted lambda_l(q) [signed]:")
    print(f"{'l':>3s}", end="")
    for qv in q_eval:
        print(f"  q={qv:.2f} ", end="")
    print()
    for l in range(L + 1):
        print(f"l={l:<2d}", end="")
        for j in range(len(q_eval)):
            print(f"  {lambdas_signed[j, l]:>8.5f}", end="")
        print()

    print("\nRelative errors [abs]:")
    for l in range(1, L + 1):
        rel = np.abs(lambdas_abs[:, l] - lambda_theo[:, l]) / np.maximum(np.abs(lambda_theo[:, l]), 1e-12)
        print(f"  l={l}: max={rel.max():.4e}, mean={rel.mean():.4e}, left(q=0.05)={rel[0]:.4e}")
    print(f"monotonicity violation counts: {n_mono_viol}")
    diff_abs_signed = np.max(np.abs(lambdas_abs - lambdas_signed))
    print(f"max |lambda_abs - lambda_signed| = {diff_abs_signed:.4e}")

    # ============================================================
    # Plots
    # ============================================================
    print("\nGenerating plots...")
    q_plot = np.linspace(q_min, Q, 160)
    theta_full = np.linspace(0.001, np.pi - 0.001, 240)   # non-singular quantities
    theta_sig = np.linspace(0.01, np.pi - 0.01, 240)      # sigma avoids the endpoints
    C = 1.0 / (4 * np.pi)
    q_list = [0.5, 1.0, 2.0, 5.0]
    colors_q = ['C0', 'C1', 'C2', 'C3']

    # ---------- Figure 1: b, b_theta, sigma, sigma*sin(theta) + abs errors ----------
    fig, axes = plt.subplots(2, 4, figsize=(24, 11))

    for qv, cq in zip(q_list, colors_q):
        qa_full = np.full_like(theta_full, qv)
        qa_sig = np.full_like(theta_sig, qv)

        b_fit = model.compute_b(qa_full, theta_full)
        b_true = vss_true_b(qv, theta_full, alpha_true, beta_true)
        bt_fit = model.compute_b_theta(qa_full, theta_full)
        bt_true = vss_true_b_theta(qv, theta_full, alpha_true, beta_true)
        sigma_fit = model.compute_sigma_diff(qa_sig, theta_sig)
        sigma_true = C * (beta_true + 2) / 2 * qv ** (alpha_true - 1) * (np.cos(theta_sig / 2)) ** beta_true
        # sigma*sin(theta) removes the 1/sin(theta) singularity: = b0^2 h |h_theta|
        ssin_fit = model.compute_sigma_diff(qa_full, theta_full) * np.sin(theta_full)
        ssin_true = (C * (beta_true + 2) / 2 * qv ** (alpha_true - 1)
                     * (np.cos(theta_full / 2)) ** beta_true) * np.sin(theta_full)

        # row 0: values (theory dashed, fit solid)
        axes[0, 0].plot(theta_full, b_true, '--', color=cq, linewidth=1.2, label=f'q={qv} theory')
        axes[0, 0].plot(theta_full, b_fit, '-', color=cq, linewidth=1.5, label=f'q={qv} fit')
        axes[0, 1].plot(theta_full, bt_true, '--', color=cq, linewidth=1.2, label=f'q={qv} theory')
        axes[0, 1].plot(theta_full, bt_fit, '-', color=cq, linewidth=1.5, label=f'q={qv} fit')
        axes[0, 2].plot(theta_sig, sigma_true, '--', color=cq, linewidth=1.2, label=f'q={qv} theory')
        axes[0, 2].plot(theta_sig, sigma_fit, '-', color=cq, linewidth=1.5, label=f'q={qv} fit')
        axes[0, 3].plot(theta_full, ssin_true, '--', color=cq, linewidth=1.2, label=f'q={qv} theory')
        axes[0, 3].plot(theta_full, ssin_fit, '-', color=cq, linewidth=1.5, label=f'q={qv} fit')

        # row 1: absolute errors (log scale)
        axes[1, 0].plot(theta_full, np.abs(b_fit - b_true), '-', color=cq, linewidth=1.5, label=f'q={qv}')
        axes[1, 1].plot(theta_full, np.abs(bt_fit - bt_true), '-', color=cq, linewidth=1.5, label=f'q={qv}')
        axes[1, 2].plot(theta_sig, np.abs(sigma_fit - sigma_true), '-', color=cq, linewidth=1.5, label=f'q={qv}')
        axes[1, 3].plot(theta_full, np.abs(ssin_fit - ssin_true), '-', color=cq, linewidth=1.5, label=f'q={qv}')

    val_titles = [r'$b(q,\theta)$', r'$\partial b/\partial\theta$',
                  r'$\sigma(q,\theta)$', r'$\sigma(q,\theta)\,\sin\theta$']
    err_titles = [r'Abs error $|b|$', r'Abs error $|\partial b/\partial\theta|$',
                  r'Abs error $|\sigma|$', r'Abs error $|\sigma\sin\theta|$']
    for j in range(4):
        axes[0, j].set_title(val_titles[j] + '  (dashed=theory, solid=fit)')
        axes[0, j].set_xlabel(r'$\theta$'); axes[0, j].legend(fontsize=7, ncol=2); axes[0, j].grid(True, alpha=0.3)
        axes[1, j].set_yscale('log')
        axes[1, j].set_title(err_titles[j])
        axes[1, j].set_xlabel(r'$\theta$'); axes[1, j].set_ylabel('absolute error')
        axes[1, j].legend(fontsize=8); axes[1, j].grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    result_path = save_dir / 'method2_level1_sigma_ridge_eta_result.png'
    plt.savefig(result_path, dpi=150)
    print(f"  saved: {result_path}")

    # ---------- Figure 2: eigenvalues (row 1), relative error (row 2), convergence (row 3) ----------
    lambdas_plot, lambdas_plot_signed, _ = model.compute_lambda(q_plot, L=L, n_theta=500)
    lambda_theo_plot = theory_lambda_values(q_plot, L, alpha_true, beta_true)
    l_list = list(range(1, min(L, 5) + 1))
    n_l = len(l_list)

    fig_e = plt.figure(figsize=(4.6 * n_l, 13))
    gs = fig_e.add_gridspec(3, n_l, height_ratios=[1.0, 1.0, 1.1])

    for i, l in enumerate(l_list):
        color = plt.cm.tab10(i)
        # row 1: eigenvalue theory vs fitted (one column per l)
        ax_v = fig_e.add_subplot(gs[0, i])
        ax_v.plot(q_plot, lambda_theo_plot[:, l], 'k--', linewidth=1.8, label='Theory')
        ax_v.plot(q_plot, lambdas_plot[:, l], '-', color=color, linewidth=1.5, label='Fitted')
        ax_v.set_title(rf'$\lambda_{{{l}}}(q)$: theory vs fitted')
        ax_v.set_xlabel(r'$q$'); ax_v.set_ylabel(rf'$\lambda_{{{l}}}(q)$')
        ax_v.legend(fontsize=8); ax_v.grid(True, alpha=0.3)

        # row 2: relative error (one column per l)
        ax_r = fig_e.add_subplot(gs[1, i])
        rel = np.abs(lambdas_plot[:, l] - lambda_theo_plot[:, l]) / np.maximum(np.abs(lambda_theo_plot[:, l]), 1e-12)
        ax_r.plot(q_plot, rel, '-', color=color, linewidth=1.5)
        ax_r.set_yscale('log')
        ax_r.set_title(rf'Relative error of $\lambda_{{{l}}}(q)$')
        ax_r.set_xlabel(r'$q$'); ax_r.set_ylabel('relative error')
        ax_r.grid(True, alpha=0.3, which='both')

    # row 3: convergence |lambda_l - lim(lambda_l)|, lim = q*sigma_total, l=1..10, log scale.
    # Plotting the absolute value on a log axis keeps the large-l curves visible
    # as they decay towards zero (they would be crushed on a linear axis).
    L_conv = 10
    n_theta_conv = 800
    lambdas_conv, _, _ = model.compute_lambda(q_plot, L=L_conv, n_theta=n_theta_conv)
    lam_limit = fitted_lambda_limit(model, q_plot, n_theta=n_theta_conv)
    ax_c = fig_e.add_subplot(gs[2, :])
    conv_colors = plt.cm.viridis(np.linspace(0.0, 0.95, L_conv))
    for l in range(1, L_conv + 1):
        ax_c.plot(q_plot, np.abs(lambdas_conv[:, l] - lam_limit), color=conv_colors[l - 1],
                  linewidth=1.3, label=f'l={l}')
    ax_c.set_yscale('log')
    ax_c.set_title(r'$|\lambda_l(q)-\lim_{l\to\infty}\lambda_l(q)|$   '
                   r'($\lim = q\,\sigma_{\mathrm{total}}(q)$, log scale, $l=1\ldots10$)')
    ax_c.set_xlabel(r'$q$'); ax_c.set_ylabel(r'$|\lambda_l(q)-\lim\lambda_l(q)|$')
    ax_c.legend(fontsize=8, ncol=10); ax_c.grid(True, alpha=0.3, which='both')

    fig_e.tight_layout()
    eigen_path = save_dir / 'method2_level1_sigma_ridge_eta_eigen.png'
    fig_e.savefig(eigen_path, dpi=150)
    print(f"  saved: {eigen_path}")

    # diagnostics
    fig2, axes2 = plt.subplots(1, 4, figsize=(24, 5))

    # normalized shapes at selected q
    ax = axes2[0]
    q_shape = [0.05, 0.1, 0.2, 1.0, 2.0, 5.0, 10.0]
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(q_shape)))
    theta_h = np.linspace(0.05, np.pi - 0.05, 220)
    h_theory = (np.cos(theta_h / 2.0)) ** ((beta_true + 2) / 2.0)
    ax.plot(theta_h, h_theory, 'k--', linewidth=2, label='Theory h')
    for c, qv in zip(colors, q_shape):
        ax.plot(theta_h, model.compute_h(np.full_like(theta_h, qv), theta_h), color=c, linewidth=1.2, label=f'q={qv}')
    ax.set_title(r'Normalized shape $h(q,\theta)$')
    ax.set_xlabel(r'$\theta$'); ax.set_ylabel(r'$h(q,\theta)$')
    ax.legend(fontsize=7, ncol=2); ax.grid(True, alpha=0.3)

    # left boundary lambda
    ax = axes2[1]
    q_left = np.linspace(q_min, 0.3, 120)
    lam_left, lam_left_signed, nviol_left = model.compute_lambda(q_left, L=L, n_theta=500)
    theo_left = theory_lambda_values(q_left, L, alpha_true, beta_true)
    for l in range(1, min(L + 1, 4)):
        ax.plot(q_left, theo_left[:, l], '--', linewidth=1.2, label=f'Theory l={l}' if l == 1 else None)
        ax.plot(q_left, lam_left[:, l], '-', linewidth=1.5, label=f'Fitted l={l}')
    ax.set_title(r'Left boundary $\lambda_l(q)$, $q\in[0.05,0.3]$')
    ax.set_xlabel(r'$q$'); ax.set_ylabel(r'$\lambda_l(q)$')
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # correction heatmap
    ax = axes2[2]
    q_hm = np.linspace(q_min, Q, 80)
    th_hm = np.linspace(0.01, np.pi - 0.01, 80)
    Qg, Tg = np.meshgrid(q_hm, th_hm, indexing='ij')
    h_full = model.compute_h(Qg.ravel(), Tg.ravel()).reshape(Qg.shape)
    # base h0 is h evaluated at any q with correction forcibly excluded not exposed; reconstruct from d0 here.
    # For plotting correction, compute h(q,theta)-mean over q as a proxy.
    h_mean = h_full.mean(axis=0, keepdims=True)
    corr_proxy = h_full - h_mean
    im = ax.pcolormesh(Tg, Qg, corr_proxy, shading='auto', cmap='RdBu_r')
    ax.set_title(r'$q$-dependent shape correction proxy')
    ax.set_xlabel(r'$\theta$'); ax.set_ylabel(r'$q$')
    fig2.colorbar(im, ax=ax)

    # scale b0(q) vs R(q)
    ax = axes2[3]
    b0_fit = model.compute_b0(q_plot)
    R_theory = np.sqrt(q_plot ** (alpha_true - 1) / np.pi)
    ax.plot(q_plot, R_theory, 'k--', label=r'Theory $R(q)$', linewidth=2)
    ax.plot(q_plot, b0_fit, 'b-', label=r'Fitted $b_0(q)$', linewidth=1.5)
    ax.set_title(r'Scale: $b_0(q)$ vs $R(q)$')
    ax.set_xlabel(r'$q$'); ax.set_ylabel(r'$b_0(q), R(q)$')
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    diag_path = save_dir / 'method2_level1_sigma_ridge_eta_diagnostics.png'
    plt.savefig(diag_path, dpi=150)
    print(f"  saved: {diag_path}")

    print("\nKey report items:")
    print("  1. log_level1_sigma_ridge_eta.txt")
    print("  2. method2_level1_sigma_ridge_eta_result.png (b, b_theta, sigma, sigma*sin(theta) + abs errors)")
    print("  3. method2_level1_sigma_ridge_eta_eigen.png (per-l eigenvalues and relative errors)")
    print("  4. method2_level1_sigma_ridge_eta_diagnostics.png")
    print("  5. relative error table, especially q=0.05 and q=0.1")
    print("  6. lambda_abs vs lambda_signed and monotonicity violation counts")

    print("\n" + "=" * 60)
    print("Done.")
    print("=" * 60)


if __name__ == '__main__':
    main()
