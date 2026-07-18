import numpy as np
import matplotlib.pyplot as plt
from cos_bermudan_project import bermudan_put_cos, bs_cumulants

plt.rcParams.update({
    'font.size': 13,
    'font.family': 'serif',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

S0, K, r, sigma, T = 100.0, 110.0, 0.1, 0.2, 1.0
cm = bs_cumulants(r, sigma, T)
cf = lambda k, dt: np.exp(1j * k * (r - 0.5 * sigma**2) * dt - 0.5 * sigma**2 * k**2 * dt)

# american price via 4-point Richardson extrapolation
# we use M = 2^d for d = d0, d0+1, d0+2, d0+3
d0 = 5
V = [bermudan_put_cos(S0, K, T, r, cm, cf, 2**d, N=512) for d in range(d0, d0 + 4)]
american = (64 * V[3] - 56 * V[2] + 14 * V[1] - V[0]) / 21

# bermudan price for increasing M values
M_values = [2, 4, 6, 8, 10, 16, 32, 64, 128, 256, 512, 4096]
prices = [bermudan_put_cos(S0, K, T, r, cm, cf, M, N=512) for M in M_values]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(M_values, prices, 'o-', color='#2E86AB', linewidth=2, markersize=8, label='Bermudan put')
ax.axhline(american, color='#C73E1D', linestyle='--', linewidth=2, 
           label=f'American put (Richardson) = {american:.6f}')
ax.set_xlabel('$M$ (number of exercise dates)')
ax.set_ylabel('Option price')
ax.set_title('Convergence of Bermudan to American Put Price')
ax.set_xscale('log')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plot_bermudan_to_american.pdf')
plt.show()

print(f"American price (Richardson): {american:.10f}")
print()
for M, p in zip(M_values, prices):
    print(f"M={M:4d}  price={p:.10f}  diff from American={abs(p - american):.2e}")