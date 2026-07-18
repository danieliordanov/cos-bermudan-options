import numpy as np
import matplotlib.pyplot as plt
from cos_bermudan_project import (bermudan_put_cos, bs_cumulants,
                                   cgmy_cumulants, cgmy_cf_step)

plt.rcParams.update({
    'font.size': 13,
    'font.family': 'serif',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

# bs parameters
S0, K, r, sigma, T = 100.0, 110.0, 0.1, 0.2, 1.0
M = 10
cm_bs = bs_cumulants(r, sigma, T)
cf_bs = lambda k, dt: np.exp(1j * k * (r - 0.5 * sigma**2) * dt - 0.5 * sigma**2 * k**2 * dt)

# cgmy parameters
S0_c, K_c, r_c, sigma_c, T_c = 100.0, 80.0, 0.1, 0.0, 1.0
C_p, G_p, M_p, Y_p = 1.0, 5.0, 5.0, 1.5
cm_cg = cgmy_cumulants(r_c, C_p, G_p, M_p, Y_p, sigma_c, T_c)
cf_cg = lambda k, dt: cgmy_cf_step(k, dt, r_c, C_p, G_p, M_p, Y_p, sigma_c)

# ref
ref_bs = bermudan_put_cos(S0, K, T, r, cm_bs, cf_bs, M, N=2048)
ref_cg = bermudan_put_cos(S0_c, K_c, T_c, r_c, cm_cg, cf_cg, M, N=2048)


d_range = list(range(4, 11))
N_vals = [2**d for d in d_range]

err_bs, err_cg = [], []
for N in N_vals:
    err_bs.append(abs(bermudan_put_cos(S0, K, T, r, cm_bs, cf_bs, M, N) - ref_bs))
    err_cg.append(abs(bermudan_put_cos(S0_c, K_c, T_c, r_c, cm_cg, cf_cg, M, N) - ref_cg))

err_bs = np.array(err_bs)
err_cg = np.array(err_cg)
err_bs[err_bs == 0] = 1e-16
err_cg[err_cg == 0] = 1e-16

# cgmy and bs convergence
fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogy(d_range, err_bs, 'o-', color='#2E86AB', linewidth=2, markersize=8, label='Black-Scholes')
ax.semilogy(d_range, err_cg, 's-', color='#A23B72', linewidth=2, markersize=8, label='CGMY')
ax.set_xlabel(r'$d$ $(N = 2^d)$')
ax.set_ylabel('Absolute error')
ax.set_title('COS Method Convergence: Bermudan Put')
ax.set_xticks(d_range)
ax.set_xticklabels([rf'$2^{{{d}}}$' for d in d_range])
ax.set_ylim(1e-16, 1e2)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot_convergence.pdf')
plt.show()

# price convergenec
prices_bs = [bermudan_put_cos(S0, K, T, r, cm_bs, cf_bs, M, N) for N in N_vals]
prices_cg = [bermudan_put_cos(S0_c, K_c, T_c, r_c, cm_cg, cf_cg, M, N) for N in N_vals]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(d_range, prices_bs, 'o-', color='#2E86AB', linewidth=2, markersize=8)
ax1.axhline(ref_bs, color='#C73E1D', linestyle=':', linewidth=2, label=f'Reference = {ref_bs:.6f}')
ax1.set_xlabel(r'$d$ $(N = 2^d)$')
ax1.set_ylabel('Price')
ax1.set_title('Black-Scholes')
ax1.set_xticks(d_range)
ax1.set_xticklabels([rf'$2^{{{d}}}$' for d in d_range])
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(d_range, prices_cg, 's-', color='#A23B72', linewidth=2, markersize=8)
ax2.axhline(ref_cg, color='#C73E1D', linestyle=':', linewidth=2, label=f'Reference = {ref_cg:.6f}')
ax2.set_xlabel(r'$d$ $(N = 2^d)$')
ax2.set_ylabel('Price')
ax2.set_title('CGMY')
ax2.set_xticks(d_range)
ax2.set_xticklabels([rf'$2^{{{d}}}$' for d in d_range])
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.suptitle('Price Convergence: Bermudan Put', fontsize=15, fontweight='bold')
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('plot_price_convergence.pdf')
plt.show()


# print table
print("BS Test 1")
print(f"{'N':>6}  {'Price':>16}  {'Error':>12}  {'Ratio':>8}")
prev_log = None
for i, N in enumerate(N_vals):
    err = err_bs[i]
    log_err = np.log(err) if err > 1e-15 else None
    if prev_log is not None and log_err is not None:
        rat = log_err / prev_log
    else:
        rat = None
    rs = f"{rat:.2f}" if rat else "  --"
    print(f"{N:>6}  {prices_bs[i]:>16.10f}  {err:>12.2e}  {rs:>8}")
    prev_log = log_err

print(f"\nCGMY Test 2")
print(f"{'N':>6}  {'Price':>16}  {'Error':>12}  {'Ratio':>8}")
prev_log = None
for i, N in enumerate(N_vals):
    err = err_cg[i]
    log_err = np.log(err) if err > 1e-15 else None
    if prev_log is not None and log_err is not None:
        rat = log_err / prev_log
    else:
        rat = None
    rs = f"{rat:.2f}" if rat else "  --"
    print(f"{N:>6}  {prices_cg[i]:>16.10f}  {err:>12.2e}  {rs:>8}")
    prev_log = log_err


# convergence for different S_0
S0_range = [80, 90, 100, 110, 120]
colors_mono = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B']

fig, ax = plt.subplots(figsize=(8, 5))
for idx, S0_i in enumerate(S0_range):
    cm_i = bs_cumulants(r, sigma, T)
    ref_i = bermudan_put_cos(S0_i, K, T, r, cm_i,
                             lambda k, dt: np.exp(1j * k * (r - 0.5 * sigma**2) * dt - 0.5 * sigma**2 * k**2 * dt),
                             M, N=2048)
    errs = []
    for d in range(4, 11):
        N = 2**d
        p = bermudan_put_cos(S0_i, K, T, r, cm_i,
                             lambda k, dt: np.exp(1j * k * (r - 0.5 * sigma**2) * dt - 0.5 * sigma**2 * k**2 * dt),
                             M, N)
        errs.append(abs(p - ref_i))
    errs = np.array(errs)
    errs[errs == 0] = 1e-16
    ax.semilogy(d_range, errs, 'o-', color=colors_mono[idx], linewidth=2,
                markersize=7, label=f'$S_0={S0_i}$')

ax.set_xlabel(r'$d$ $(N = 2^d)$')
ax.set_ylabel('Absolute error')
ax.set_title('Convergence for different spots (BS)')
ax.set_xticks(d_range)
ax.set_xticklabels([rf'$2^{{{d}}}$' for d in d_range])
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot_vary_spots.pdf')
plt.show()


# varying Y under cgmy
Y_values = [0.5, 0.85, 1.5]
colors_Y = ['#2E86AB', '#F18F01', '#A23B72']

fig, ax = plt.subplots(figsize=(8, 5))
for idx, Y_i in enumerate(Y_values):
    cm_i = cgmy_cumulants(r_c, C_p, G_p, M_p, Y_i, sigma_c, T_c)
    cf_i = lambda k, dt, Y=Y_i: cgmy_cf_step(k, dt, r_c, C_p, G_p, M_p, Y, sigma_c)
    ref_i = bermudan_put_cos(S0_c, K_c, T_c, r_c, cm_i, cf_i, M, N=2048)
    errs = []
    for d in range(4, 11):
        N = 2**d
        p = bermudan_put_cos(S0_c, K_c, T_c, r_c, cm_i, cf_i, M, N)
        errs.append(abs(p - ref_i))
    errs = np.array(errs)
    errs[errs == 0] = 1e-16
    ax.semilogy(d_range, errs, 'o-', color=colors_Y[idx], linewidth=2,
                markersize=7, label=f'$Y={Y_i}$')

ax.set_xlabel(r'$d$ $(N = 2^d)$')
ax.set_ylabel('Absolute error')
ax.set_title('Convergence for Different CGMY Activity ($Y$)')
ax.set_xticks(d_range)
ax.set_xticklabels([rf'$2^{{{d}}}$' for d in d_range])
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot_vary_Y.pdf')
plt.show()