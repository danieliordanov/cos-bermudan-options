import numpy as np
from scipy.fftpack import fft, ifft
import scipy.stats as st
import scipy.special as stFunc


def bs_cumulants(r, sigma, T):
    return np.array([(r - 0.5 * sigma**2) * T, sigma**2 * T, 0.0])


def cgmy_cf_step(k, dt, r, C, G, M_param, Y, sigma):
    i = 1j
    phi_jump = np.exp(dt * C * stFunc.gamma(-Y) * (
        np.power(M_param - i * k, Y) - np.power(M_param, Y) +
        np.power(G + i * k, Y) - np.power(G, Y)))
    omega = -C * stFunc.gamma(-Y) * (
        np.power(M_param - 1, Y) - np.power(M_param, Y) +
        np.power(G + 1, Y) - np.power(G, Y))
    mu = r + omega - 0.5 * sigma**2
    return phi_jump * np.exp(i * k * mu * dt - 0.5 * sigma**2 * k**2 * dt)


def cgmy_cumulants(r, C, G, M_param, Y, sigma, T):
    c1 = (r - 0.5 * sigma**2) * T + C * T * stFunc.gamma(1 - Y) * (
        np.power(M_param, Y - 1) - np.power(G, Y - 1))
    c2 = sigma**2 * T + C * T * stFunc.gamma(2 - Y) * (
        np.power(M_param, Y - 2) + np.power(G, Y - 2))
    c4 = C * T * stFunc.gamma(4 - Y) * (
        np.power(M_param, Y - 4) + np.power(G, Y - 4))
    return np.array([c1, c2, c4])


def cos_truncation(cm, L=6):
    w = np.sqrt(cm[1] + np.sqrt(cm[2]))
    return cm[0] - L * w, cm[0] + L * w


def put_payoff_coeff(a, b, k):
    Hk = np.exp(a) / (1 + k * k)
    Hk += (-np.cos(a * k) + k * np.sin(a * k)) / (1 + k * k)
    Hk[0] -= a
    Hk[1:] -= np.sin(a * k[1:]) / k[1:]
    return Hk


def put_exercise_coeff(a, k, xs):
    d = k * (xs - a)
    sd, cd = np.sin(d), np.cos(d)
    Gk = -(cd * np.exp(xs) - np.exp(a) + k * sd * np.exp(xs)) / (1 + k * k)
    Gk[1:] += sd[1:] / k[1:]
    Gk[0] += xs - a
    return Gk


def continuation_fft(xs, b, N, a, k, uk, dt, r):
    s = (b - a) / np.pi
    kN = k + N / s

    mj = np.zeros(N, dtype=complex)
    mj[1:] = (np.exp(1j * (b - a) * k[1:]) - np.exp(1j * (xs - a) * k[1:])) / (k[1:] * s)
    mj[0] = 1j * (b - xs) / s

    mj_n = -np.conj(mj)
    mj_p = (np.exp(1j * (b - a) * kN) - np.exp(1j * (xs - a) * kN)) / kN

    hank = np.concatenate((mj_p[::-1], mj[::-1]))
    toep = np.concatenate((mj_n, [0.0], mj[:0:-1]))
    upad = np.concatenate((uk, np.zeros(N)))

    fu = fft(upad)
    rs = ifft(fft(toep) * fu)[:N]

    sv = np.ones(2 * N)
    sv[1::2] = -1
    rc = ifft(fft(hank) * sv * fu)[:N][::-1]

    return np.exp(-r * dt) / np.pi * np.imag(rs + rc)


def newton_exercise(a, b, k, x0, Bk, K, r, dt):
    xs = np.atleast_1d(float(x0))

    for _ in range(5):
        eph = np.exp(1j * k * (xs - a))
        bph = Bk * eph

        cv = np.exp(-r * dt) * 2 / (b - a) * K * np.real(bph.sum(0))
        dcv = np.exp(-r * dt) * 2 / (b - a) * K * (-k * np.imag(bph)).sum(0)

        pv = np.where(xs <= 0, K * (1 - np.exp(xs)), 0.0)
        dpv = np.where(xs <= 0, -K * np.exp(xs), 0.0)

        xs = xs - (cv - pv) / (dcv - dpv)

    return np.clip(xs, a, b).squeeze()


def bermudan_put_cos(S, K, T, r, cm, cf_step, M, N=128):
    x0 = np.log(S / K)
    dt = T / M
    a, b = cos_truncation(cm)
    k = np.arange(N) * np.pi / (b - a)

    Vk = put_payoff_coeff(a, b, k)
    Vk[0] *= 0.5

    phi = cf_step(k, dt)
    xs = 0.0

    for m in range(M - 1, 0, -1):
        Bk = Vk * phi
        xs = newton_exercise(a, b, k, xs, Bk, K, r, dt)
        Ck = continuation_fft(xs, b, N, a, k, Bk, dt, r)
        Gk = put_exercise_coeff(a, k, xs)
        Vk = Ck + Gk
        Vk[0] *= 0.5

    Bk = Vk * phi
    price = np.exp(-r * dt) * 2 / (b - a) * K * np.real(
        (Bk * np.exp(1j * k * (x0 - a))).sum(0))
    return float(price)


def bs_put_analytic(S, K, r, sigma, T):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return st.norm.cdf(-d2) * K * np.exp(-r * T) - st.norm.cdf(-d1) * S