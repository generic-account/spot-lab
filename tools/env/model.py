"""Default environment model (arch.md §12.3): 2-regime compound process.

Regimes C (calm) and T (turbulent) follow a 2-state CTMC with stationary
turbulent fraction ``pi_T`` and mean turbulent sojourn ``tau_T_s``.  Pool events
arrive as Poisson(lambda_r); each event has severity f ~ Beta(mean m_r, conc c_r)
and (fraction victim mapping) hits each exposed instance independently w.p. f.

Shape = (pi_T, kappa = lambda_T / lambda_C, tau_T_s, severity per regime).
Scale: lambda_C, lambda_T are solved from
    h = sum_r pi_r * lambda_r * m_r        (per instance-day)

Bin likelihood (5-min bins, regime held constant within a bin): for a specific
set of k exposed instances, P(all k survive the bin | r) =
    g_r(k) = exp(-lambda_r * dt * (1 - psi_r(k))),  psi_r(k) = E[(1-f)^k]
and by inclusion-exclusion
    P(d | m, r) = C(m, d) * sum_{j=0}^{d} (-1)^j C(d, j) g_r(m - d + j).
Only lambda_r * (1 - psi_r(k)), k = 1..m, enters: within a bin, h and the first
m binomial moments of f are what is identified.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Sequence, Tuple

DAY = 86400.0


@dataclass
class Severity:
    mean: float
    conc: float

    @property
    def a(self) -> float:
        return self.mean * self.conc

    @property
    def b(self) -> float:
        return (1.0 - self.mean) * self.conc

    def psi(self, k: int) -> float:
        """E[(1-f)^k] for f ~ Beta(a, b)."""
        a, b = self.a, self.b
        p = 1.0
        for i in range(k):
            p *= (b + i) / (a + b + i)
        return p


@dataclass
class Shape:
    pi_T: float
    kappa: float
    tau_T_s: float
    sev_C: Severity
    sev_T: Severity

    def to_params(self) -> dict:
        return {
            "pi_T": self.pi_T,
            "kappa": self.kappa,
            "tau_T_s": self.tau_T_s,
            "severity": {"C": {"mean": self.sev_C.mean, "conc": self.sev_C.conc},
                         "T": {"mean": self.sev_T.mean, "conc": self.sev_T.conc}},
        }

    @staticmethod
    def from_params(p: dict) -> "Shape":
        s = p["severity"]
        return Shape(p["pi_T"], p["kappa"], p["tau_T_s"],
                     Severity(s["C"]["mean"], s["C"]["conc"]),
                     Severity(s["T"]["mean"], s["T"]["conc"]))


@dataclass
class Model:
    h_per_day: float
    shape: Shape

    # ---- derived rates -------------------------------------------------------------
    @property
    def pi(self) -> Tuple[float, float]:
        return (1.0 - self.shape.pi_T, self.shape.pi_T)

    def lambdas_per_s(self) -> Tuple[float, float]:
        """(lambda_C, lambda_T) in pool events per second, matched to h."""
        piC, piT = self.pi
        s = self.shape
        denom = piC * s.sev_C.mean + piT * s.kappa * s.sev_T.mean
        lam_c_day = self.h_per_day / denom
        return lam_c_day / DAY, s.kappa * lam_c_day / DAY

    def switch_rates_per_s(self) -> Tuple[float, float]:
        """(q_CT, q_TC)."""
        piC, piT = self.pi
        q_tc = 1.0 / self.shape.tau_T_s
        q_ct = q_tc * piT / piC if piC > 0 else math.inf
        return q_ct, q_tc

    def mean_cycle_s(self) -> float:
        q_ct, q_tc = self.switch_rates_per_s()
        return 1.0 / q_ct + 1.0 / q_tc

    def transition(self, dt: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        piC, piT = self.pi
        q_ct, q_tc = self.switch_rates_per_s()
        e = math.exp(-(q_ct + q_tc) * dt)
        return ((piC + piT * e, piT * (1 - e)), (piC * (1 - e), piT + piC * e))

    def severity(self, r: int) -> Severity:
        return self.shape.sev_C if r == 0 else self.shape.sev_T

    # ---- likelihood pieces -----------------------------------------------------------
    def emission_table(self, m_max: int, dt: float) -> List[List[List[float]]]:
        """E[r][m][d] = P(d losses among m exposed in a bin of length dt | regime r)."""
        lam = self.lambdas_per_s()
        out = []
        for r in (0, 1):
            sev = self.severity(r)
            g = [math.exp(-lam[r] * dt * (1.0 - sev.psi(k))) for k in range(m_max + 1)]
            tab = []
            for m in range(m_max + 1):
                row = []
                for d in range(m + 1):
                    acc = 0.0
                    for j in range(d + 1):
                        acc += (-1) ** j * math.comb(d, j) * g[m - d + j]
                    row.append(max(math.comb(m, d) * acc, 0.0))
                tab.append(row)
            out.append(tab)
        return out

    # ---- analytic statistics -----------------------------------------------------------
    def stationary_hazard_per_day(self) -> float:
        lam = self.lambdas_per_s()
        return sum(self.pi[r] * lam[r] * self.severity(r).mean for r in (0, 1)) * DAY

    def cluster_rates_per_day(self, n_ref: int) -> List[float]:
        """r_k (k = 0..n_ref): stationary rate of pool events hitting exactly k of a
        fully exposed reference fleet of n_ref (beta-binomial)."""
        lam = self.lambdas_per_s()
        out = [0.0] * (n_ref + 1)
        for r in (0, 1):
            sev = self.severity(r)
            for k in range(n_ref + 1):
                out[k] += self.pi[r] * lam[r] * DAY * betabinom_pmf(k, n_ref, sev.a, sev.b)
        return out

    def burstiness_B(self, n_ref: int = 16, window_s: float = 120.0) -> float:
        """Analytic B = P(another loss in a fully exposed reference fleet of ``n_ref`` within
        ±``window_s`` | a loss) (arch §12.3 F2 burstiness axis; empirical counterpart:
        ``tools.env.stats.burstiness_B``).

        A loss comes from regime r with probability ∝ π_r λ_r E[K_r] (K_r ~ beta-binomial victims
        of one pool event). Given the loss, its event's size is size-biased, so no other victim
        in the same event has probability p_r(1)/E[K_r]; other loss-producing events arrive at
        ν_r = λ_r (1 − p_r(0)). Approximation (labelled): the regime is held fixed over the
        ±window (window ≪ τ_T), so P(no other | r) = p_r(1)/E[K_r] · exp(−2 w ν_r)."""
        lam = self.lambdas_per_s()
        num = den = 0.0
        for r in (0, 1):
            sev = self.severity(r)
            p0 = betabinom_pmf(0, n_ref, sev.a, sev.b)
            p1 = betabinom_pmf(1, n_ref, sev.a, sev.b)
            ek = n_ref * sev.mean
            w = self.pi[r] * lam[r] * ek
            if w <= 0 or ek <= 0:
                continue
            nu = lam[r] * (1.0 - p0)
            num += w * (p1 / ek) * math.exp(-2.0 * window_s * nu)
            den += w
        return 1.0 - num / den if den > 0 else math.nan


def betabinom_pmf(k: int, n: int, a: float, b: float) -> float:
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + math.lgamma(k + a) + math.lgamma(n - k + b) - math.lgamma(n + a + b)
                    + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b))


# --------------------------------------------------------------------------------------
# forward algorithm on run-length-compressed bins
# --------------------------------------------------------------------------------------

def bins_from_counts(counts: Sequence[int]) -> List[Tuple[int, int]]:
    """[(m_prev, d)] per bin; d = net drop (lower bound when relaunches are hidden)."""
    return [(counts[i - 1], max(0, counts[i - 1] - counts[i])) for i in range(1, len(counts))]


def run_length(bins: Sequence[Tuple[int, int]]) -> List[Tuple[int, int, int]]:
    """[(m, d, L)]; all bins with m == 0 are collapsed to (0, 0) (no event information)."""
    out: List[List[int]] = []
    for m, d in bins:
        key = (0, 0) if m == 0 else (m, d)
        if out and (out[-1][0], out[-1][1]) == key:
            out[-1][2] += 1
        else:
            out.append([key[0], key[1], 1])
    return [tuple(x) for x in out]


def _mat_mul(A, B):
    return ((A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
            (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]))


def _mat_pow_scaled(M, L: int):
    """Returns (N, log_scale) with M^L = exp(log_scale) * N."""
    result = ((1.0, 0.0), (0.0, 1.0))
    rlog = 0.0
    base = M
    blog = 0.0
    while L > 0:
        if L & 1:
            result = _mat_mul(result, base)
            rlog += blog
            s = max(abs(result[0][0]), abs(result[0][1]), abs(result[1][0]), abs(result[1][1]))
            if s > 0:
                result = tuple(tuple(x / s for x in row) for row in result)
                rlog += math.log(s)
        L >>= 1
        if L:
            base = _mat_mul(base, base)
            blog *= 2
            s = max(abs(base[0][0]), abs(base[0][1]), abs(base[1][0]), abs(base[1][1]))
            if s > 0:
                base = tuple(tuple(x / s for x in row) for row in base)
                blog += math.log(s)
    return result, rlog


def loglik(model: Model, runs: Sequence[Tuple[int, int, int]], dt: float = 300.0,
           m_max: int = 4) -> float:
    """Exact forward log-likelihood (regime constant within each bin; stationary start)."""
    E = model.emission_table(m_max, dt)
    P = model.transition(dt)
    alpha = model.pi
    ll = 0.0
    cache: Dict[Tuple[int, int, int], tuple] = {}
    for m, d, L in runs:
        e0 = E[0][m][d] if m > 0 else 1.0
        e1 = E[1][m][d] if m > 0 else 1.0
        # one step: alpha' = (alpha P) * e
        Mx = ((P[0][0] * e0, P[0][1] * e1), (P[1][0] * e0, P[1][1] * e1))
        if L == 1:
            N, lg = Mx, 0.0
        else:
            key = (m, d, L)
            if key not in cache:
                cache[key] = _mat_pow_scaled(Mx, L)
            N, lg = cache[key]
        a0 = alpha[0] * N[0][0] + alpha[1] * N[1][0]
        a1 = alpha[0] * N[0][1] + alpha[1] * N[1][1]
        s = a0 + a1
        if not (s > 0) or not math.isfinite(s):
            return -math.inf
        ll += math.log(s) + lg
        alpha = (a0 / s, a1 / s)
    return ll


def posterior_turbulent(model: Model, bins: Sequence[Tuple[int, int]], dt: float = 300.0,
                        m_max: int = 4) -> List[float]:
    """Smoothed P(regime = T) per bin (forward-backward, uncompressed)."""
    E = model.emission_table(m_max, dt)
    P = model.transition(dt)
    n = len(bins)
    fw = []
    alpha = model.pi
    prev = None
    for i, (m, d) in enumerate(bins):
        e = (E[0][m][d], E[1][m][d]) if m > 0 else (1.0, 1.0)
        a = ((alpha[0] * P[0][0] + alpha[1] * P[1][0]) * e[0],
             (alpha[0] * P[0][1] + alpha[1] * P[1][1]) * e[1])
        s = a[0] + a[1]
        alpha = (a[0] / s, a[1] / s)
        fw.append(alpha)
    beta = (1.0, 1.0)
    post = [0.0] * n
    for i in range(n - 1, -1, -1):
        g0 = fw[i][0] * beta[0]
        g1 = fw[i][1] * beta[1]
        post[i] = g1 / (g0 + g1)
        m, d = bins[i]
        e = (E[0][m][d], E[1][m][d]) if m > 0 else (1.0, 1.0)
        b0 = P[0][0] * e[0] * beta[0] + P[0][1] * e[1] * beta[1]
        b1 = P[1][0] * e[0] * beta[0] + P[1][1] * e[1] * beta[1]
        s = b0 + b1
        beta = (b0 / s, b1 / s)
    return post
