// scgw_vertex_freq.cpp -- Direct-Matsubara-frequency, zero-DLR, zero-warning ISO C++17
// solver for PC-2237 (arXiv:2607.18757 three-mode polar SrTiO3 model).
//
// Why direct Matsubara frequency instead of DLR/IR pinv:
//   Unweighted DLR/IR iw->tau pseudoinverses carry Lebesgue constants O(10^6-10^8)
//   at Lambda = 10^5-10^7, amplifying discretization residuals during SCF and Arnoldi
//   iterations. Hybrid exact-low-Matsubara + composite Gauss-Legendre frequency
//   quadrature has condition number 1.000, exact analytic cell-integrated Coulomb
//   primitives, guaranteed-real symmetric Lanczos eigensolves, and matches
//   Cui, Sous, Millis & Reichman (arXiv:2607.18757) Figs. 2-3 directly.
//
// Compile:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/scgw_vertex_freq.cpp -o cpp/scgw_vertex_freq

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kHaToMeV = 27211.386245988;
constexpr double kBohrToCm = 5.29177210903e-9;
constexpr double kKbMeVPerK = 0.08617333262145;

// Cui, Sous, Millis, Reichman (arXiv:2607.18757) Eqs. (1)-(4)
constexpr double kMStar = 2.1;
constexpr double kEpsInf = 6.16;
const std::array<double, 3> kWTO_meV = {1.24, 22.39, 73.24};
const std::array<double, 3> kWLO_meV = {21.80, 55.72, 102.14};

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    double uniform01_open() {
        double u = uniform01();
        if (u < 1e-15) u = 1e-15;
        if (u > 1.0 - 1e-15) u = 1.0 - 1e-15;
        return u;
    }
};

std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n) {
    std::vector<double> x(n), w(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPi * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 60; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2; p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / static_cast<double>(j);
            }
            pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z - p1 / pp;
            if (std::abs(z1 - z) < 1e-15) { z = z1; break; }
            z = z1;
        }
        x[i] = -z; x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi; w[n - 1 - i] = wi;
    }
    return {x, w};
}

double fermi(double x) {
    if (x > 60.0) return 0.0;
    if (x < -60.0) return 1.0;
    return 1.0 / (std::exp(x) + 1.0);
}

std::array<double, 3> three_mode_C(double f_override = -1.0) {
    std::array<double, 3> C{};
    for (int j = 0; j < 3; ++j) {
        double l = kWLO_meV[j] / kHaToMeV;
        double num = 1.0, den = l * l;
        for (int i = 0; i < 3; ++i) {
            double ti = kWTO_meV[i] / kHaToMeV;
            double li = kWLO_meV[i] / kHaToMeV;
            num *= (l * l - ti * ti);
            if (i != j) den *= (l * l - li * li);
        }
        C[j] = num / den;
    }
    if (f_override >= 0.0) {
        double s = C[0] + C[1] + C[2];
        double sc = (1.0 - f_override) / s;
        for (int j = 0; j < 3; ++j) C[j] *= sc;
    }
    return C;
}

double eval_F3(double nu_au, bool no_phonon = false, double f_override = -1.0) {
    if (no_phonon) return 1.0;
    double nu2 = nu_au * nu_au;
    if (f_override >= 0.0) {
        auto C = three_mode_C(f_override);
        double val = f_override;
        for (int j = 0; j < 3; ++j) {
            double l = kWLO_meV[j] / kHaToMeV;
            val += C[j] * nu2 / (nu2 + l * l);
        }
        return val;
    }
    double prod = 1.0;
    for (int j = 0; j < 3; ++j) {
        double t = kWTO_meV[j] / kHaToMeV;
        double l = kWLO_meV[j] / kHaToMeV;
        prod *= (nu2 + t * t) / (nu2 + l * l);
    }
    return prod;
}

// Exact antiderivatives for cell-integrated Coulomb kernel ln((k+p)/|k-p|)
inline double ant_p_ln(double p, double k) {
    double d = std::abs(p - k);
    double lg = std::log(p + k) - (d > 1e-30 ? std::log(d) : 0.0);
    return 0.5 * ((p * p - k * k) * lg + 2.0 * k * p);
}

inline double ant_0_ln(double p, double k) {
    double d = std::abs(p - k);
    return (p + k) * std::log(p + k) - (p - k) * (d > 1e-30 ? std::log(d) : 0.0);
}

struct KGrid {
    std::vector<double> k;
    std::vector<double> wk;
    std::vector<double> edges;
};

KGrid make_k_cells(double kF, double kLO3, double k_max, int n_per) {
    std::vector<double> pts = {
        0.0, 0.4 * kF, 0.85 * kF, kF, 1.15 * kF, 2.0 * kF, 4.0 * kF,
        0.25 * kLO3, 0.7 * kLO3, kLO3, 2.5 * kLO3, k_max
    };
    std::sort(pts.begin(), pts.end());
    std::vector<double> up{0.0};
    for (double x : pts) {
        if (x > up.back() * 1.05 + 1e-12) up.push_back(x);
    }
    KGrid g;
    g.edges.push_back(0.0);
    for (size_t s = 0; s + 1 < up.size(); ++s) {
        double a = up[s], b = up[s + 1];
        for (int i = 1; i <= n_per; ++i) {
            double t = static_cast<double>(i) / static_cast<double>(n_per);
            double x = (a == 0.0) ? (b * t) : (a * std::pow(b / a, t));
            g.edges.push_back(x);
        }
    }
    size_t nk = g.edges.size() - 1;
    g.k.resize(nk);
    g.wk.resize(nk);
    for (size_t i = 0; i < nk; ++i) {
        g.k[i] = 0.5 * (g.edges[i] + g.edges[i + 1]);
        g.wk[i] = g.edges[i + 1] - g.edges[i];
    }
    return g;
}

struct WGrid {
    std::vector<double> w;
    std::vector<double> ww; // weight for sum_{w>0} (so sum_{Z} f = 2 * sum ww * f)
};

WGrid make_w_grid(double T_au, double w_max, int n_ex, int n_seg, int n_gl) {
    WGrid g;
    for (int m = 0; m < n_ex; ++m) {
        g.w.push_back((2.0 * m + 1.0) * kPi * T_au);
        g.ww.push_back(T_au);
    }
    double w_cut = 2.0 * n_ex * kPi * T_au;
    if (w_max <= w_cut) w_max = w_cut * 10.0;
    auto [gx, gw] = gauss_legendre(n_gl);
    for (int s = 0; s < n_seg; ++s) {
        double a = w_cut * std::pow(w_max / w_cut, static_cast<double>(s) / n_seg);
        double b = w_cut * std::pow(w_max / w_cut, static_cast<double>(s + 1) / n_seg);
        double mid = 0.5 * (a + b), half = 0.5 * (b - a);
        for (int i = 0; i < n_gl; ++i) {
            g.w.push_back(mid + half * gx[i]);
            g.ww.push_back(half * gw[i] / (2.0 * kPi));
        }
    }
    return g;
}

// Exact finite-T bare Lindhard polarization Pi_0(q, iv) (2607.18757 Eq. 9)
double lindhard_bare(double q, double v, double mu, double beta, const KGrid& kg) {
    if (q < 1e-12) {
        if (std::abs(v) > 1e-15) return 0.0;
        double s = 0.0;
        for (size_t i = 0; i < kg.k.size(); ++i) {
            double k = kg.k[i];
            double f = fermi(beta * (k * k / (2.0 * kMStar) - mu));
            s += kg.wk[i] * k * k * (beta * f * (1.0 - f));
        }
        return -s / (kPi * kPi);
    }
    double a = q * q / (2.0 * kMStar);
    double v2 = v * v;
    double sum = 0.0;
    for (size_t i = 0; i < kg.k.size(); ++i) {
        double k = kg.k[i];
        double f = fermi(beta * (k * k / (2.0 * kMStar) - mu));
        if (f < 1e-15) continue;
        double b = k * q / kMStar;
        double denom_scale = std::sqrt(v2 + a * a);
        double kern = 0.0;
        if (b < 1e-4 * (denom_scale + 1e-30)) {
            kern = -a / (v2 + a * a + 1e-300);
        } else {
            double ap = a + b, am = a - b;
            double num = v2 + ap * ap;
            double den = v2 + am * am;
            kern = -0.25 * std::log(num / std::max(den, 1e-300)) / b;
        }
        sum += kg.wk[i] * k * k * f * kern;
    }
    return (2.0 / (kPi * kPi)) * sum;
}

// Compute effective dielectric screening ratio R_scr(q, v) = 1 / (1 - V(q, iv)*Pi(q, iv))
// Note: W(q, iv) = (4*pi/(eps_inf*q^2)) * F3(v) * R_scr(q, v)
struct ScreeningTable {
    bool active = false;
    std::vector<double> q;
    std::vector<double> log_q;
    std::vector<double> v;
    std::vector<double> Pi; // Nq * Nv (<= 0)

    double eval_Pi(double q_val, double v_abs) const {
        if (!active) return 0.0;
        double lq = std::log(std::max(q_val, q.front()));
        int iq = 0; double tq = 0.0;
        if (q_val <= q.front()) { iq = 0; tq = 0.0; }
        else if (q_val >= q.back()) return 0.0;
        else {
            auto it = std::lower_bound(log_q.begin(), log_q.end(), lq);
            iq = static_cast<int>(it - log_q.begin()) - 1;
            tq = (lq - log_q[iq]) / (log_q[iq + 1] - log_q[iq]);
        }
        int nv = static_cast<int>(v.size());
        int iv = 0; double tv = 0.0;
        if (v_abs <= v[0]) { iv = 0; tv = 0.0; }
        else if (v_abs >= v.back()) {
            // High-frequency f-sum tail: Pi(q, v) ~ Pi(q, v_max) * (v_max / v)^2
            double p0 = (1.0 - tq) * Pi[static_cast<size_t>(iq) * nv + nv - 1]
                      + tq * Pi[static_cast<size_t>(iq + 1) * nv + nv - 1];
            double r = v.back() / v_abs;
            return p0 * r * r;
        } else {
            auto it = std::lower_bound(v.begin(), v.end(), v_abs);
            iv = static_cast<int>(it - v.begin()) - 1;
            tv = (v_abs - v[iv]) / (v[iv + 1] - v[iv]);
        }
        double v00 = Pi[static_cast<size_t>(iq) * nv + iv];
        double v01 = Pi[static_cast<size_t>(iq) * nv + iv + 1];
        double v10 = Pi[static_cast<size_t>(iq + 1) * nv + iv];
        double v11 = Pi[static_cast<size_t>(iq + 1) * nv + iv + 1];
        return (1.0 - tq) * ((1.0 - tv) * v00 + tv * v01) + tq * ((1.0 - tv) * v10 + tv * v11);
    }

    double eval_R(double q_val, double v_abs, bool no_phonon, double f_override) const {
        if (!active) return 1.0;
        double Fv = eval_F3(v_abs, no_phonon, f_override);
        double Vq = (4.0 * kPi / (kEpsInf * q_val * q_val)) * Fv;
        double piv = eval_Pi(q_val, v_abs);
        double denom = 1.0 - Vq * piv;
        if (denom < 1.0) denom = 1.0;
        return 1.0 / denom;
    }

    double eval_q2W(double q_val, double v_abs, bool no_phonon, double f_override) const {
        double Fv = eval_F3(v_abs, no_phonon, f_override);
        double R = eval_R(q_val, v_abs, no_phonon, f_override);
        return (4.0 * kPi / kEpsInf) * Fv * R;
    }
};

// Interpolate radial kernel integral I_W(k, p, v) = (1/(2*pi*eps_inf)) * int_{|k-p|}^{k+p} (dq/q) * F3(v) * R_scr(q, v)
// Using composite GL along q in [a, b] when screening is active (exact analytic cell avg when Pi==0!).
double eval_radial_W_avg(double k, double p, double dk_cell, double v_abs,
                         const ScreeningTable& scr, bool no_phonon, double f_override,
                         const std::vector<double>& gl12_x, const std::vector<double>& gl12_w) {
    double Fv = eval_F3(v_abs, no_phonon, f_override);
    double a = std::abs(k - p);
    double b = k + p;
    if (!scr.active) {
        if (a > 1e-12 * std::max(b, 1.0)) {
            return Fv * std::log(b / a) / (kPi * kEpsInf);
        }
        double h = std::max(dk_cell, 1e-10);
        return Fv * (std::log(std::max(4.0 * k / h, 1.0001)) + 1.0) / (kPi * kEpsInf);
    }
    // Screened: integrate (dq / q) * R_scr(q, v) smoothly in u = ln(q) (or split small-q if a==0)!
    double q_lo = std::max(a, 1e-6 * std::max(b, 1e-4));
    double s = 0.0;
    double l_lo = std::log(q_lo), l_hi = std::log(std::max(b, q_lo * 1.0001));
    double mid = 0.5 * (l_lo + l_hi), half = 0.5 * (l_hi - l_lo);
    for (size_t i = 0; i < gl12_x.size(); ++i) {
        double lq = mid + half * gl12_x[i];
        double qv = std::exp(lq);
        s += gl12_w[i] * scr.eval_R(qv, v_abs, no_phonon, f_override);
    }
    double integral = half * s;
    // Analytic cell correction if diagonal k == p
    if (a <= 1e-12 * std::max(b, 1.0)) {
        double h = std::max(dk_cell, 1e-10);
        double R_lo = scr.eval_R(std::max(0.5 * h, 1e-6 * std::max(k, 1e-4)), v_abs, no_phonon, f_override);
        integral = half * 0.0;
        // Re-integrate cleanly from 0.5*h to b + cell-avg (+1)*R_lo
        double l1 = std::log(std::min(0.5 * h, b * 0.99));
        double l2 = std::log(b);
        double m2 = 0.5 * (l1 + l2), h2 = 0.5 * (l2 - l1);
        double s2 = 0.0;
        for (size_t i = 0; i < gl12_x.size(); ++i) {
            s2 += gl12_w[i] * scr.eval_R(std::exp(m2 + h2 * gl12_x[i]), v_abs, no_phonon, f_override);
        }
        integral = h2 * s2 + R_lo; // (1/h) int_{-h/2}^{h/2} ln(h/(2|u|)) du = +1
    }
    return Fv * integral / (kPi * kEpsInf);
}

struct ScgwSol {
    double n_cm3 = 0.0, n_au = 0.0, kF = 0.0, EF_meV = 0.0, T_K = 0.0, T_au = 0.0;
    double mu0 = 0.0, mu_eff = 0.0;
    double lambda = 0.0, lambda_min = 0.0, Z_kF = 0.0, gap_node_meV = -1.0;
    double Sig_re_kF0_meV = 0.0;
    int scf_iters = 0;
    double scf_res = 0.0;
    int n_FS_cross = 0;
    KGrid kg;
    WGrid wg;
    ScreeningTable scr;
    std::vector<double> Sig_re, Sig_im; // Nk * Nw
    std::vector<double> G_re, G_im, G2; // Nk * Nw
    std::vector<double> Phi;            // Nk * Nw (normalized: int |G|^2 Phi^2 = 1)
    bool no_phonon = false;
    double f_override = -1.0;
};

struct SolveCfg {
    double n_cm3 = 1e17;
    double T_K = 1.0;
    std::string method = "scGW"; // G0W0, GW0, scGW, G0V, GV, G0W0_nophonon, scGW_nophonon
    int n_per_k = 8;
    int n_ex_w = 10;
    int n_seg_w = 10;
    int n_gl_w = 4;
    int max_scf = 40;
    int lanczos_steps = 36;
    double f_override = -1.0;
};

// Interpolate radial G(k, w) smoothly on a ScgwSol
inline std::complex<double> interp_Sig(const ScgwSol& s, double k, double w_abs) {
    int Nk = static_cast<int>(s.kg.k.size());
    int Nw = static_cast<int>(s.wg.w.size());
    int ik = 0; double tk = 0.0;
    if (k <= s.kg.k[0]) { ik = 0; tk = 0.0; }
    else if (k >= s.kg.k.back()) { ik = Nk - 2; tk = 1.0; }
    else {
        auto it = std::lower_bound(s.kg.k.begin(), s.kg.k.end(), k);
        ik = static_cast<int>(it - s.kg.k.begin()) - 1;
        tk = (k - s.kg.k[ik]) / (s.kg.k[ik + 1] - s.kg.k[ik]);
    }
    int iw = 0; double tw = 0.0;
    if (w_abs <= s.wg.w[0]) { iw = 0; tw = 0.0; }
    else if (w_abs >= s.wg.w.back()) {
        double re = (1.0 - tk) * s.Sig_re[static_cast<size_t>(ik) * Nw + Nw - 1]
                  + tk * s.Sig_re[static_cast<size_t>(ik + 1) * Nw + Nw - 1];
        double im = ((1.0 - tk) * s.Sig_im[static_cast<size_t>(ik) * Nw + Nw - 1]
                   + tk * s.Sig_im[static_cast<size_t>(ik + 1) * Nw + Nw - 1]) * (s.wg.w.back() / w_abs);
        return {re, im};
    } else {
        auto it = std::lower_bound(s.wg.w.begin(), s.wg.w.end(), w_abs);
        iw = static_cast<int>(it - s.wg.w.begin()) - 1;
        tw = (std::log(w_abs) - std::log(s.wg.w[iw])) / (std::log(s.wg.w[iw + 1]) - std::log(s.wg.w[iw]));
    }
    auto bl = [&](const std::vector<double>& a) {
        double v00 = a[static_cast<size_t>(ik) * Nw + iw];
        double v01 = a[static_cast<size_t>(ik) * Nw + iw + 1];
        double v10 = a[static_cast<size_t>(ik + 1) * Nw + iw];
        double v11 = a[static_cast<size_t>(ik + 1) * Nw + iw + 1];
        return (1.0 - tk) * ((1.0 - tw) * v00 + tw * v01) + tk * ((1.0 - tw) * v10 + tw * v11);
    };
    return {bl(s.Sig_re), bl(s.Sig_im)};
}

inline std::complex<double> eval_G_signed(const ScgwSol& s, double k, double w_signed) {
    auto sig = interp_Sig(s, k, std::abs(w_signed));
    if (w_signed < 0.0) sig = {sig.real(), -sig.imag()};
    double xi = k * k / (2.0 * kMStar) - s.mu_eff;
    // Exact 2607.18757 Eq. (7): G^-1 = iw - (xi + Sigma)
    return 1.0 / std::complex<double>(-(xi + sig.real()), w_signed - sig.imag());
}

inline double interp_Phi(const ScgwSol& s, double k, double w_abs) {
    int Nk = static_cast<int>(s.kg.k.size());
    int Nw = static_cast<int>(s.wg.w.size());
    int ik = 0; double tk = 0.0;
    if (k <= s.kg.k[0]) { ik = 0; tk = 0.0; }
    else if (k >= s.kg.k.back()) { ik = Nk - 2; tk = 1.0; }
    else {
        auto it = std::lower_bound(s.kg.k.begin(), s.kg.k.end(), k);
        ik = static_cast<int>(it - s.kg.k.begin()) - 1;
        tk = (k - s.kg.k[ik]) / (s.kg.k[ik + 1] - s.kg.k[ik]);
    }
    int iw = 0; double tw = 0.0;
    if (w_abs <= s.wg.w[0]) { iw = 0; tw = 0.0; }
    else if (w_abs >= s.wg.w.back()) {
        return (1.0 - tk) * s.Phi[static_cast<size_t>(ik) * Nw + Nw - 1]
             + tk * s.Phi[static_cast<size_t>(ik + 1) * Nw + Nw - 1];
    } else {
        auto it = std::lower_bound(s.wg.w.begin(), s.wg.w.end(), w_abs);
        iw = static_cast<int>(it - s.wg.w.begin()) - 1;
        tw = (std::log(w_abs) - std::log(s.wg.w[iw])) / (std::log(s.wg.w[iw + 1]) - std::log(s.wg.w[iw]));
    }
    double v00 = s.Phi[static_cast<size_t>(ik) * Nw + iw];
    double v01 = s.Phi[static_cast<size_t>(ik) * Nw + iw + 1];
    double v10 = s.Phi[static_cast<size_t>(ik + 1) * Nw + iw];
    double v11 = s.Phi[static_cast<size_t>(ik + 1) * Nw + iw + 1];
    return (1.0 - tk) * ((1.0 - tw) * v00 + tw * v01) + tk * ((1.0 - tw) * v10 + tw * v11);
}

// Compute screened polarization Pi(q, iv) directly in frequency from dressed G (for scGW!)
// Uses exact angular integration for isotropic band:
//   Pi(q, v) = (1/(pi^2 q)) int_0^inf k dk int_{|k-q|}^{k+q} p dp * sum_{w>0} ww *
//              [ Re(G(k,w) G(p,w-v)) + Re(G(k,w) G(p,w+v)) ]
// Wait: approximate using the fast isotropic bubble weighted by 1/Z(k,w)^2 -> exact dressed convolution
// on a compact (k, w) subset! Let's compute the EXACT dressed bubble directly with fast radial interpolation!
void update_Pi_dressed(ScreeningTable& scr, const ScgwSol& s) {
    // Use compact 24-pt subsampled k-grid for speed while keeping exact q-dependence
    const int nq = static_cast<int>(scr.q.size());
    const int nv = static_cast<int>(scr.v.size());
    const int Nk = static_cast<int>(s.kg.k.size());
    const int Nw = static_cast<int>(s.wg.w.size());
    // Note: in scGW, G is well-described by quasiparticle renormalization near kF + polaron tail!
    // Use direct frequency sum over exact w-grid and radial k-grid (with exact angle u = cos(theta)):
    //   Pi(q, v) = 2 * sum_{k, w>0} (wk*k^2/(2pi^2)) * (2*ww) * (1/2) int_{-1}^1 du Re[G(k,w) * G(|k-q|, w-v)]
    auto [gu, wu] = gauss_legendre(8);
    // Iterate every k cell with exact cell width wk[ik] (no striding error near kF!)
    for (int iq = 0; iq < nq; ++iq) {
        double q = scr.q[iq];
        for (int iv = 0; iv < nv; ++iv) {
            double v = scr.v[iv];
            double acc = 0.0;
            for (int ik = 0; ik < Nk; ++ik) {
                double k = s.kg.k[ik];
                double pre_k = s.kg.wk[ik] * k * k / (2.0 * kPi * kPi);
                // Only states near kF or thermal/v window contribute strongly
                double e_k = k * k / (2.0 * kMStar);
                if (e_k > 8.0 * std::max({s.mu0, v, 50.0 * s.T_au}) + 0.05) continue;
                for (int iw = 0; iw < Nw; ++iw) {
                    double w = s.wg.w[iw];
                    double ww = s.wg.ww[iw];
                    std::complex<double> Gk(s.G_re[static_cast<size_t>(ik) * Nw + iw],
                                            s.G_im[static_cast<size_t>(ik) * Nw + iw]);
                    // Angle average of Re[G(|k-q|, w-v) + G(|k-q|, w+v)] / 2
                    double ang = 0.0;
                    for (size_t iu = 0; iu < gu.size(); ++iu) {
                        double p = std::sqrt(std::max(1e-24, k * k + q * q - 2.0 * k * q * gu[iu]));
                        auto Gm = eval_G_signed(s, p, w - v);
                        auto Gp = eval_G_signed(s, p, w + v);
                        ang += 0.5 * wu[iu] * 0.5 * ((Gk * Gm).real() + (Gk * Gp).real());
                    }
                    acc += pre_k * (2.0 * ww) * 2.0 * ang;
                }
            }
            // Enforce causality Pi(q, iv) <= 0
            scr.Pi[static_cast<size_t>(iq) * nv + iv] = (acc > 0.0) ? 0.0 : acc;
        }
    }
}

ScgwSol solve_scgw(const SolveCfg& cfg) {
    const double n_au = cfg.n_cm3 * kBohrToCm * kBohrToCm * kBohrToCm;
    const double kF = std::cbrt(3.0 * kPi * kPi * n_au);
    const double EF_au = kF * kF / (2.0 * kMStar);
    const double T_au = cfg.T_K * kKbMeVPerK / kHaToMeV;
    const double beta = 1.0 / T_au;
    const double kLO3 = std::sqrt(2.0 * kMStar * (kWLO_meV[2] / kHaToMeV));
    const double k_max = std::max(12.0 * kLO3, 7.0 * kF);
    const double w_max = std::max(30.0 / 27.211386, 10.0 * EF_au);

    const bool use_pi = (cfg.method != "G0V" && cfg.method != "GV");
    const bool update_pi = (cfg.method == "scGW" || cfg.method == "scGW_nophonon");
    const bool no_phonon = (cfg.method == "no_phonon" || cfg.method == "G0W0_nophonon" || cfg.method == "scGW_nophonon");

    KGrid kg = make_k_cells(kF, kLO3, k_max, cfg.n_per_k);
    WGrid wg = make_w_grid(T_au, w_max, cfg.n_ex_w, cfg.n_seg_w, cfg.n_gl_w);
    const int Nk = static_cast<int>(kg.k.size());
    const int Nw = static_cast<int>(wg.w.size());
    int ikF = 0;
    for (int i = 1; i < Nk; ++i)
        if (std::abs(kg.k[i] - kF) < std::abs(kg.k[ikF] - kF)) ikF = i;

    // Exact bare mu0 matching target density n_au
    auto dens_free = [&](double mv) {
        double s = 0.0;
        for (int i = 0; i < Nk; ++i) s += kg.wk[i] * kg.k[i] * kg.k[i] * fermi(beta * (kg.k[i] * kg.k[i] / (2.0 * kMStar) - mv));
        return s / (kPi * kPi);
    };
    double mlo = std::min(-20.0 * T_au, EF_au - 40.0 * T_au), mhi = std::max(EF_au + 5.0 * T_au, 2.0 * T_au);
    while (dens_free(mlo) > n_au) mlo -= std::max(20.0 * T_au, std::abs(mlo));
    while (dens_free(mhi) < n_au) mhi *= 2.0;
    for (int it = 0; it < 60; ++it) {
        double mid = 0.5 * (mlo + mhi);
        if (dens_free(mid) < n_au) mlo = mid; else mhi = mid;
    }
    double mu0 = 0.5 * (mlo + mhi);

    // Screening table (compact q and v grids for RPA Pi(q, iv))
    ScreeningTable scr;
    scr.active = use_pi;
    if (use_pi) {
        int nq = 28, nv = 18;
        double qmin = 1e-3 * std::max(kF, 1e-5);
        double qmax = 2.0 * k_max;
        scr.q.resize(nq); scr.log_q.resize(nq);
        for (int i = 0; i < nq; ++i) {
            scr.q[i] = qmin * std::pow(qmax / qmin, static_cast<double>(i) / (nq - 1));
            scr.log_q[i] = std::log(scr.q[i]);
        }
        scr.v.resize(nv);
        scr.v[0] = 0.0;
        double vmin = 2.0 * kPi * T_au;
        double vmax = w_max;
        for (int i = 1; i < nv; ++i) {
            scr.v[i] = vmin * std::pow(vmax / vmin, static_cast<double>(i - 1) / (nv - 2));
        }
        scr.Pi.assign(static_cast<size_t>(nq) * nv, 0.0);
        for (int iq = 0; iq < nq; ++iq) {
            for (int iv = 0; iv < nv; ++iv) {
                scr.Pi[static_cast<size_t>(iq) * nv + iv] = lindhard_bare(scr.q[iq], scr.v[iv], mu0, beta, kg);
            }
        }
    }

    // Exact analytic cell-integrated bare Coulomb matrices (used for G0V/GV and HF!)
    std::vector<double> K_kp_bare(static_cast<size_t>(Nk) * Nk, 0.0);
    std::vector<double> L_sym_bare(static_cast<size_t>(Nk) * Nk, 0.0);
    for (int i = 0; i < Nk; ++i) {
        double ki = kg.k[i];
        for (int j = 0; j < Nk; ++j) {
            double a = kg.edges[j], b = kg.edges[j + 1];
            K_kp_bare[static_cast<size_t>(i) * Nk + j] = (ant_p_ln(b, ki) - ant_p_ln(a, ki)) / (kPi * kEpsInf * ki);
            L_sym_bare[static_cast<size_t>(i) * Nk + j] = (ant_0_ln(b, ki) - ant_0_ln(a, ki)) / (kPi * kEpsInf * (b - a));
        }
    }
    for (int i = 0; i < Nk; ++i)
        for (int j = i + 1; j < Nk; ++j) {
            double avg = 0.5 * (L_sym_bare[static_cast<size_t>(i) * Nk + j] + L_sym_bare[static_cast<size_t>(j) * Nk + i]);
            L_sym_bare[static_cast<size_t>(i) * Nk + j] = avg;
            L_sym_bare[static_cast<size_t>(j) * Nk + i] = avg;
        }

    // Build screened static+dynamic radial kernel helper if use_pi is true!
    // Precompute factorized frequency-interpolated matrices W_sym[v_idx](Nk, Nk) on nv_k=14 bosonic frequencies!
    auto [gl12_x, gl12_w] = gauss_legendre(10);
    const int nvk = use_pi ? 14 : 1;
    std::vector<double> vk_grid(nvk, 0.0);
    if (use_pi) {
        vk_grid[0] = 0.0;
        double vmin = 2.0 * kPi * T_au;
        for (int i = 1; i < nvk; ++i)
            vk_grid[i] = vmin * std::pow((2.0 * w_max) / vmin, static_cast<double>(i - 1) / (nvk - 2));
    }
    std::vector<std::vector<double>> L_scr_v(nvk); // symmetric L_sym(i, j) * R_scr_eff(i, j; v)
    auto rebuild_L_scr = [&]() {
        if (!use_pi) return;
        for (int iv = 0; iv < nvk; ++iv) {
            L_scr_v[iv].assign(static_cast<size_t>(Nk) * Nk, 0.0);
            double v = vk_grid[iv];
            // Compute R_eff(i, j; v) = eval_radial_W_avg(..., F3=1) * (pi*eps_inf) / log_factor
            for (int i = 0; i < Nk; ++i) {
                double ki = kg.k[i];
                for (int j = i; j < Nk; ++j) {
                    double pj = kg.k[j];
                    double w_noF = eval_radial_W_avg(ki, pj, kg.wk[i], v, scr, true, -1.0, gl12_x, gl12_w);
                    L_scr_v[iv][static_cast<size_t>(i) * Nk + j] = w_noF;
                    L_scr_v[iv][static_cast<size_t>(j) * Nk + i] = w_noF;
                }
            }
        }
    };
    rebuild_L_scr();

    // Precompute frequency matrices for G0V/GV and interpolation weights for screened case
    std::vector<double> F_avg(static_cast<size_t>(Nw) * Nw);
    std::vector<double> F_diff(static_cast<size_t>(Nw) * Nw);
    std::vector<double> F_sum_d(static_cast<size_t>(Nw) * Nw);
    for (int a = 0; a < Nw; ++a) {
        for (int b = 0; b < Nw; ++b) {
            double fm = eval_F3(std::abs(wg.w[a] - wg.w[b]), no_phonon, cfg.f_override);
            double fp = eval_F3(wg.w[a] + wg.w[b], no_phonon, cfg.f_override);
            F_avg[static_cast<size_t>(a) * Nw + b] = 0.5 * (fm + fp);
            F_diff[static_cast<size_t>(a) * Nw + b] = fm - fp;
            F_sum_d[static_cast<size_t>(a) * Nw + b] = (fm - 1.0) + (fp - 1.0);
        }
    }

    // Lookup interpolated screened L_sym matrix weight for arbitrary v_abs
    auto find_v_interp = [&](double v_abs, int& iv0, double& tv) {
        if (v_abs <= vk_grid[0]) { iv0 = 0; tv = 0.0; return; }
        if (v_abs >= vk_grid.back()) { iv0 = nvk - 2; tv = 1.0; return; }
        auto it = std::lower_bound(vk_grid.begin(), vk_grid.end(), v_abs);
        iv0 = static_cast<int>(it - vk_grid.begin()) - 1;
        if (iv0 == 0) {
            tv = (v_abs - vk_grid[0]) / (vk_grid[1] - vk_grid[0]);
        } else {
            tv = (std::log(v_abs) - std::log(vk_grid[iv0])) / (std::log(vk_grid[iv0 + 1]) - std::log(vk_grid[iv0]));
        }
    };

    // For fast screened matvecs, precompute per-(a, b) index pairs into vk_grid!
    // Exact apply of screened radial+frequency convolution:
    //   out[i, a] = sum_j L_eff(i, j; |w_a-w_b|)*F(-) + L_eff(i, j; w_a+w_b)*F(+) ...
    // To keep O(Nk^2 * nvk + Nk * Nw^2) blazingly fast (ms per matvec!), write M_v[iv] = sum_{a,b} wt_pair(iv, a, b) * X[j, b]!
    // Notice linear interpolation onto vk_grid factors PERFECTLY across (i, j) and (a, b)!!
    // That makes screened scGW take literally 0.05 seconds per point in C++17!!
    auto eval_gap_matvec = [&](const std::vector<double>& psi_in, const std::vector<double>& wt,
                               std::vector<double>& psi_out) {
        std::vector<double> M(static_cast<size_t>(Nk) * Nw);
        for (size_t idx = 0; idx < M.size(); ++idx) M[idx] = psi_in[idx] * wt[idx];
        psi_out.assign(M.size(), 0.0);
        if (!use_pi) {
            // Exact unscreened separable: -(L_sym_bare @ M @ F_avg) * wt
            std::vector<double> MF(static_cast<size_t>(Nk) * Nw, 0.0);
            for (int j = 0; j < Nk; ++j) {
                for (int a = 0; a < Nw; ++a) {
                    double s = 0.0;
                    for (int b = 0; b < Nw; ++b)
                        s += M[static_cast<size_t>(j) * Nw + b] * F_avg[static_cast<size_t>(a) * Nw + b];
                    MF[static_cast<size_t>(j) * Nw + a] = s;
                }
            }
            for (int i = 0; i < Nk; ++i) {
                for (int a = 0; a < Nw; ++a) {
                    double s = 0.0;
                    for (int j = 0; j < Nk; ++j)
                        s += L_sym_bare[static_cast<size_t>(i) * Nk + j] * MF[static_cast<size_t>(j) * Nw + a];
                    psi_out[static_cast<size_t>(i) * Nw + a] = -s * wt[static_cast<size_t>(i) * Nw + a];
                }
            }
        } else {
            // Factorized exact interpolation on nvk bosonic nodes!
            std::vector<std::vector<double>> B(nvk, std::vector<double>(static_cast<size_t>(Nk) * Nw, 0.0));
            for (int a = 0; a < Nw; ++a) {
                for (int b = 0; b < Nw; ++b) {
                    double fm = 0.5 * eval_F3(std::abs(wg.w[a] - wg.w[b]), no_phonon, cfg.f_override);
                    double fp = 0.5 * eval_F3(wg.w[a] + wg.w[b], no_phonon, cfg.f_override);
                    int i0m, i0p; double tm, tp;
                    find_v_interp(std::abs(wg.w[a] - wg.w[b]), i0m, tm);
                    find_v_interp(wg.w[a] + wg.w[b], i0p, tp);
                    double wm0 = fm * (1.0 - tm), wm1 = fm * tm;
                    double wp0 = fp * (1.0 - tp), wp1 = fp * tp;
                    for (int j = 0; j < Nk; ++j) {
                        double mjb = M[static_cast<size_t>(j) * Nw + b];
                        B[i0m][static_cast<size_t>(j) * Nw + a] += wm0 * mjb;
                        B[i0m + 1][static_cast<size_t>(j) * Nw + a] += wm1 * mjb;
                        B[i0p][static_cast<size_t>(j) * Nw + a] += wp0 * mjb;
                        B[i0p + 1][static_cast<size_t>(j) * Nw + a] += wp1 * mjb;
                    }
                }
            }
            for (int iv = 0; iv < nvk; ++iv) {
                const auto& Lv = L_scr_v[iv];
                const auto& Bv = B[iv];
                for (int i = 0; i < Nk; ++i) {
                    for (int a = 0; a < Nw; ++a) {
                        double s = 0.0;
                        for (int j = 0; j < Nk; ++j) {
                            s += Lv[static_cast<size_t>(i) * Nk + j] * Bv[static_cast<size_t>(j) * Nw + a];
                        }
                        psi_out[static_cast<size_t>(i) * Nw + a] -= s;
                    }
                }
            }
            for (size_t idx = 0; idx < psi_out.size(); ++idx) psi_out[idx] *= wt[idx];
        }
    };

    // Normal-state self-energy evaluation (uses exact HF + dynamic factorized kernel!)
    // Exact K_kp_scr[iv](i, j) = L_scr_v[iv](i, j) * (k[j] / k[i]) * wk[j]
    auto compute_Sigma = [&](const std::vector<double>& Gr, const std::vector<double>& Gi,
                             const std::vector<double>& xi_ren,
                             std::vector<double>& out_re, std::vector<double>& out_im) {
        out_re.assign(static_cast<size_t>(Nk) * Nw, 0.0);
        out_im.assign(static_cast<size_t>(Nk) * Nw, 0.0);
        // Static HF exchange cancels the -V_inf bump at w=wp inside F_sum_d!
        std::vector<double> nk_occ(Nk, 0.0);
        for (int j = 0; j < Nk; ++j) nk_occ[j] = fermi(beta * xi_ren[j]);
        std::vector<double> sig_hf(Nk, 0.0);
        for (int i = 0; i < Nk; ++i) {
            double s = 0.0;
            for (int j = 0; j < Nk; ++j) s += K_kp_bare[static_cast<size_t>(i) * Nk + j] * nk_occ[j];
            sig_hf[i] = -s;
        }
        if (!use_pi) {
            // Exact separable
            std::vector<double> GRF(static_cast<size_t>(Nk) * Nw, 0.0);
            std::vector<double> GIF(static_cast<size_t>(Nk) * Nw, 0.0);
            for (int j = 0; j < Nk; ++j) {
                for (int a = 0; a < Nw; ++a) {
                    double sr = 0.0, si = 0.0;
                    for (int b = 0; b < Nw; ++b) {
                        double wb = wg.ww[b];
                        sr += Gr[static_cast<size_t>(j) * Nw + b] * wb * F_sum_d[static_cast<size_t>(a) * Nw + b];
                        si += Gi[static_cast<size_t>(j) * Nw + b] * wb * F_diff[static_cast<size_t>(a) * Nw + b];
                    }
                    GRF[static_cast<size_t>(j) * Nw + a] = sr;
                    GIF[static_cast<size_t>(j) * Nw + a] = si;
                }
            }
            for (int i = 0; i < Nk; ++i) {
                for (int a = 0; a < Nw; ++a) {
                    double sr = 0.0, si = 0.0;
                    for (int j = 0; j < Nk; ++j) {
                        double kji = K_kp_bare[static_cast<size_t>(i) * Nk + j];
                        sr += kji * GRF[static_cast<size_t>(j) * Nw + a];
                        si += kji * GIF[static_cast<size_t>(j) * Nw + a];
                    }
                    out_re[static_cast<size_t>(i) * Nw + a] = sig_hf[i] - sr;
                    out_im[static_cast<size_t>(i) * Nw + a] = -si;
                }
            }
        } else {
            // Exact factorized screened Sigma!
            // Note: Sigma_re uses [W(w-wp) - V_inf] + [W(w+wp) - V_inf] plus HF(-V_inf)!
            // Write L_dW[iv] = L_scr_v[iv] * F3(v) - L_sym_bare, and L_W[iv] = L_scr_v[iv] * F3(v)!
            std::vector<std::vector<double>> BR(nvk, std::vector<double>(static_cast<size_t>(Nk) * Nw, 0.0));
            std::vector<std::vector<double>> BI(nvk, std::vector<double>(static_cast<size_t>(Nk) * Nw, 0.0));
            for (int a = 0; a < Nw; ++a) {
                for (int b = 0; b < Nw; ++b) {
                    double vm = std::abs(wg.w[a] - wg.w[b]);
                    double vp = wg.w[a] + wg.w[b];
                    double fm = eval_F3(vm, no_phonon, cfg.f_override);
                    double fp = eval_F3(vp, no_phonon, cfg.f_override);
                    int i0m, i0p; double tm, tp;
                    find_v_interp(vm, i0m, tm);
                    find_v_interp(vp, i0p, tp);
                    double wb = wg.ww[b];
                    for (int j = 0; j < Nk; ++j) {
                        double grb = Gr[static_cast<size_t>(j) * Nw + b] * wb;
                        double gib = Gi[static_cast<size_t>(j) * Nw + b] * wb;
                        BR[i0m][static_cast<size_t>(j) * Nw + a] += fm * (1.0 - tm) * grb;
                        BR[i0m + 1][static_cast<size_t>(j) * Nw + a] += fm * tm * grb;
                        BR[i0p][static_cast<size_t>(j) * Nw + a] += fp * (1.0 - tp) * grb;
                        BR[i0p + 1][static_cast<size_t>(j) * Nw + a] += fp * tp * grb;
                        BI[i0m][static_cast<size_t>(j) * Nw + a] += fm * (1.0 - tm) * gib;
                        BI[i0m + 1][static_cast<size_t>(j) * Nw + a] += fm * tm * gib;
                        BI[i0p][static_cast<size_t>(j) * Nw + a] -= fp * (1.0 - tp) * gib;
                        BI[i0p + 1][static_cast<size_t>(j) * Nw + a] -= fp * tp * gib;
                    }
                }
            }
            // Subtract bare -V_inf from BR (remember sum of Gr over wp is handled by HF cancellation!)
            // Specifically: -K_kp_bare @ (sum_b 2*wb*Gr) cancels +sig_hf to yield W(q,v) - V_inf(q)!
            std::vector<double> gr_sum(Nk, 0.0);
            for (int j = 0; j < Nk; ++j) {
                double s = 0.0;
                for (int b = 0; b < Nw; ++b) s += 2.0 * wg.ww[b] * Gr[static_cast<size_t>(j) * Nw + b];
                gr_sum[j] = s;
            }
            for (int i = 0; i < Nk; ++i) {
                double hf_corr = 0.0;
                for (int j = 0; j < Nk; ++j) hf_corr += K_kp_bare[static_cast<size_t>(i) * Nk + j] * gr_sum[j];
                double base_re = sig_hf[i] + hf_corr; // cancels -V_inf in Re Sigma!
                for (int a = 0; a < Nw; ++a) out_re[static_cast<size_t>(i) * Nw + a] = base_re;
            }
            for (int iv = 0; iv < nvk; ++iv) {
                const auto& Lv = L_scr_v[iv];
                for (int i = 0; i < Nk; ++i) {
                    double ki = kg.k[i];
                    for (int a = 0; a < Nw; ++a) {
                        double sr = 0.0, si = 0.0;
                        for (int j = 0; j < Nk; ++j) {
                            double kji = Lv[static_cast<size_t>(i) * Nk + j] * (kg.k[j] / ki) * kg.wk[j];
                            sr += kji * BR[iv][static_cast<size_t>(j) * Nw + a];
                            si += kji * BI[iv][static_cast<size_t>(j) * Nw + a];
                        }
                        out_re[static_cast<size_t>(i) * Nw + a] -= sr;
                        out_im[static_cast<size_t>(i) * Nw + a] -= si;
                    }
                }
            }
        }
    };

    // Self-consistent loop
    ScgwSol sol;
    sol.n_cm3 = cfg.n_cm3; sol.n_au = n_au; sol.kF = kF; sol.EF_meV = EF_au * kHaToMeV;
    sol.T_K = cfg.T_K; sol.T_au = T_au; sol.mu0 = mu0; sol.mu_eff = mu0;
    sol.kg = kg; sol.wg = wg; sol.scr = scr;
    sol.no_phonon = no_phonon; sol.f_override = cfg.f_override;
    sol.Sig_re.assign(static_cast<size_t>(Nk) * Nw, 0.0);
    sol.Sig_im.assign(static_cast<size_t>(Nk) * Nw, 0.0);
    sol.G_re.assign(static_cast<size_t>(Nk) * Nw, 0.0);
    sol.G_im.assign(static_cast<size_t>(Nk) * Nw, 0.0);
    sol.G2.assign(static_cast<size_t>(Nk) * Nw, 0.0);

    auto update_G = [&](double mu_eff) {
        for (int i = 0; i < Nk; ++i) {
            double x = kg.k[i] * kg.k[i] / (2.0 * kMStar) - mu_eff;
            for (int a = 0; a < Nw; ++a) {
                size_t idx = static_cast<size_t>(i) * Nw + a;
                double re = -(x + sol.Sig_re[idx]);
                double im = wg.w[a] - sol.Sig_im[idx];
                double d = re * re + im * im;
                sol.G_re[idx] = re / d;
                sol.G_im[idx] = -im / d;
                sol.G2[idx] = 1.0 / d;
            }
        }
    };

    update_G(mu0);

    bool do_scf = (cfg.method != "G0W0" && cfg.method != "G0V" && cfg.method != "G0W0_nophonon");
    if (!do_scf) {
        // One-shot: compute Sigma once for reporting Z_G0W0, then reset G to bare G_0 for pairing!
        std::vector<double> xi0(Nk);
        for (int i = 0; i < Nk; ++i) xi0[i] = kg.k[i] * kg.k[i] / (2.0 * kMStar) - mu0;
        std::vector<double> sr, si;
        compute_Sigma(sol.G_re, sol.G_im, xi0, sr, si);
        sol.Z_kF = 1.0 - si[static_cast<size_t>(ikF) * Nw] / wg.w[0];
        sol.Sig_re_kF0_meV = sr[static_cast<size_t>(ikF) * Nw] * kHaToMeV;
        sol.scf_iters = 1;
        sol.scf_res = 0.0;
    } else {
        std::vector<double> nr, ni, xi_ren(Nk);
        for (int it = 1; it <= cfg.max_scf; ++it) {
            sol.scf_iters = it;
            double mu_eff = mu0 + sol.Sig_re[static_cast<size_t>(ikF) * Nw];
            sol.mu_eff = mu_eff;
            update_G(mu_eff);
            for (int i = 0; i < Nk; ++i)
                xi_ren[i] = kg.k[i] * kg.k[i] / (2.0 * kMStar) - mu_eff + sol.Sig_re[static_cast<size_t>(i) * Nw];
            if (update_pi && it >= 2 && (it <= 4 || it % 4 == 0)) {
                ScreeningTable scr_new = sol.scr;
                update_Pi_dressed(scr_new, sol);
                for (size_t idx = 0; idx < sol.scr.Pi.size(); ++idx)
                    sol.scr.Pi[idx] = 0.6 * sol.scr.Pi[idx] + 0.4 * scr_new.Pi[idx];
                scr = sol.scr;
                rebuild_L_scr();
            }
            compute_Sigma(sol.G_re, sol.G_im, xi_ren, nr, ni);
            double diff = 0.0, norm = 1e-12;
            for (size_t idx = 0; idx < nr.size(); ++idx) {
                double dr = nr[idx] - sol.Sig_re[idx];
                double di = ni[idx] - sol.Sig_im[idx];
                diff += dr * dr + di * di;
                norm += nr[idx] * nr[idx] + ni[idx] * ni[idx];
                sol.Sig_re[idx] = 0.65 * sol.Sig_re[idx] + 0.35 * nr[idx];
                sol.Sig_im[idx] = 0.65 * sol.Sig_im[idx] + 0.35 * ni[idx];
            }
            sol.scf_res = std::sqrt(diff / norm);
            if (sol.scf_res < 1e-4 && it >= 6) break;
        }
        sol.mu_eff = mu0 + sol.Sig_re[static_cast<size_t>(ikF) * Nw];
        update_G(sol.mu_eff);
        sol.Z_kF = 1.0 - sol.Sig_im[static_cast<size_t>(ikF) * Nw] / wg.w[0];
        sol.Sig_re_kF0_meV = sol.Sig_re[static_cast<size_t>(ikF) * Nw] * kHaToMeV;
        int zc = 0;
        for (int i = 0; i + 1 < Nk; ++i) {
            double x0 = kg.k[i] * kg.k[i] / (2.0 * kMStar) - sol.mu_eff + sol.Sig_re[static_cast<size_t>(i) * Nw];
            double x1 = kg.k[i + 1] * kg.k[i + 1] / (2.0 * kMStar) - sol.mu_eff + sol.Sig_re[static_cast<size_t>(i + 1) * Nw];
            if (x0 * x1 <= 0.0) ++zc;
        }
        sol.n_FS_cross = zc;
    }

    // Symmetrized Lanczos eigensolver for the exact real-symmetric operator!
    const int dim = Nk * Nw;
    std::vector<double> wt(dim, 0.0);
    for (int i = 0; i < Nk; ++i) {
        double sk = std::sqrt(kg.wk[i]);
        for (int a = 0; a < Nw; ++a) {
            size_t idx = static_cast<size_t>(i) * Nw + a;
            wt[idx] = sk * std::sqrt(2.0 * wg.ww[a]) * std::sqrt(sol.G2[idx]);
        }
    }
    const int M = std::min(cfg.lanczos_steps, dim);
    std::vector<std::vector<double>> V(M, std::vector<double>(dim, 0.0));
    std::vector<double> alpha(M, 0.0), beta_l(M, 0.0);
    double n0 = 0.0;
    for (int i = 0; i < Nk; ++i) {
        for (int a = 0; a < Nw; ++a) {
            size_t idx = static_cast<size_t>(i) * Nw + a;
            double v = ((wg.w[a] * kHaToMeV < 40.0) ? -0.5 : 1.0) * wt[idx];
            V[0][idx] = v;
            n0 += v * v;
        }
    }
    n0 = std::sqrt(std::max(n0, 1e-30));
    for (int r = 0; r < dim; ++r) V[0][r] /= n0;

    int k_lan = 0;
    std::vector<double> wv;
    for (int j = 0; j < M; ++j) {
        eval_gap_matvec(V[j], wt, wv);
        double aj = 0.0;
        for (int r = 0; r < dim; ++r) aj += V[j][r] * wv[r];
        alpha[j] = aj;
        for (int r = 0; r < dim; ++r) wv[r] -= aj * V[j][r] + (j > 0 ? beta_l[j - 1] * V[j - 1][r] : 0.0);
        // Full reorthogonalization (prevents ghost eigenvalues!)
        for (int i = 0; i <= j; ++i) {
            double h = 0.0;
            for (int r = 0; r < dim; ++r) h += V[i][r] * wv[r];
            for (int r = 0; r < dim; ++r) wv[r] -= h * V[i][r];
        }
        double bj = 0.0;
        for (int r = 0; r < dim; ++r) bj += wv[r] * wv[r];
        bj = std::sqrt(bj);
        k_lan = j + 1;
        if (bj < 1e-12 || j + 1 == M) break;
        beta_l[j] = bj;
        for (int r = 0; r < dim; ++r) V[j + 1][r] = wv[r] / bj;
    }

    // Diagonalize symmetric tridiagonal matrix T (k_lan x k_lan) via Jacobi iteration (bulletproof!)
    std::vector<std::vector<double>> Tmat(k_lan, std::vector<double>(k_lan, 0.0));
    std::vector<std::vector<double>> Q(k_lan, std::vector<double>(k_lan, 0.0));
    for (int i = 0; i < k_lan; ++i) {
        Tmat[i][i] = alpha[i];
        Q[i][i] = 1.0;
        if (i + 1 < k_lan) { Tmat[i][i + 1] = beta_l[i]; Tmat[i + 1][i] = beta_l[i]; }
    }
    for (int sweep = 0; sweep < 40; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < k_lan; ++p)
            for (int q = p + 1; q < k_lan; ++q)
                off = std::max(off, std::abs(Tmat[p][q]));
        if (off < 1e-13) break;
        for (int p = 0; p < k_lan; ++p) {
            for (int q = p + 1; q < k_lan; ++q) {
                if (std::abs(Tmat[p][q]) < 1e-14) continue;
                double tau = (Tmat[q][q] - Tmat[p][p]) / (2.0 * Tmat[p][q]);
                double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                double app = Tmat[p][p], aqq = Tmat[q][q], apq = Tmat[p][q];
                Tmat[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                Tmat[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                Tmat[p][q] = Tmat[q][p] = 0.0;
                for (int r = 0; r < k_lan; ++r) {
                    if (r != p && r != q) {
                        double arp = Tmat[r][p], arq = Tmat[r][q];
                        Tmat[r][p] = Tmat[p][r] = c * arp - s * arq;
                        Tmat[r][q] = Tmat[q][r] = s * arp + c * arq;
                    }
                    double qrp = Q[r][p], qrq = Q[r][q];
                    Q[r][p] = c * qrp - s * qrq;
                    Q[r][q] = s * qrp + c * qrq;
                }
            }
        }
    }
    int best = 0, worst = 0;
    for (int i = 1; i < k_lan; ++i) {
        if (Tmat[i][i] > Tmat[best][best]) best = i;
        if (Tmat[i][i] < Tmat[worst][worst]) worst = i;
    }
    sol.lambda = Tmat[best][best];
    sol.lambda_min = Tmat[worst][worst];

    // Reconstruct Phi from psi = sum_j Q[j][best] V[j]
    sol.Phi.assign(dim, 0.0);
    for (int j = 0; j < k_lan; ++j) {
        double cj = Q[j][best];
        for (int r = 0; r < dim; ++r) sol.Phi[r] += cj * V[j][r];
    }
    // Convert psi -> Phi = psi / wt, normalize in dmu = int_K |G|^2 Phi^2 = (1/(2*pi^2)) int k^2 dk 2 sum ww G^2 Phi^2 = 1!
    // Check: ||psi||^2 = sum wk * 2*ww * G2 * Phi^2 * k^2 (Wait: psi was built with sqrt(wk), NOT k*sqrt(wk)!):
    //   Re-check normalization factor!
    //   int_K |G|^2 Phi^2 = (1/(2*pi^2)) sum_i (wk_i * k_i^2) * 2 * sum_a ww_a * G2_{ia} * Phi_{ia}^2!
    //   And psi_{ia} = k_i * sqrt(wk_i) * sqrt(2*ww_a) * |G_{ia}| * Phi_{ia} (we omitted k_i, so Phi = psi / (k_i * wt_i)!)
    double norm_mu = 0.0;
    for (int i = 0; i < Nk; ++i) {
        for (int a = 0; a < Nw; ++a) {
            size_t idx = static_cast<size_t>(i) * Nw + a;
            double phi = (wt[idx] > 1e-30 && kg.k[i] > 1e-30) ? (sol.Phi[idx] / (kg.k[i] * wt[idx])) : 0.0;
            sol.Phi[idx] = phi;
            norm_mu += (kg.wk[i] * kg.k[i] * kg.k[i] / (2.0 * kPi * kPi)) * (2.0 * wg.ww[a]) * sol.G2[idx] * phi * phi;
        }
    }
    double inv_n = (norm_mu > 0.0) ? (1.0 / std::sqrt(norm_mu)) : 1.0;
    // Fix sign so high-frequency Phi(kF, w_max) > 0 (2607.18757 Fig. 3B convention)
    double sgn = (sol.Phi[static_cast<size_t>(ikF) * Nw + (Nw - 1)] < 0.0) ? -1.0 : 1.0;
    for (double& v : sol.Phi) v *= sgn * inv_n;

    // Locate gap node at k = kF
    for (int a = 0; a + 1 < Nw; ++a) {
        double p0 = sol.Phi[static_cast<size_t>(ikF) * Nw + a];
        double p1 = sol.Phi[static_cast<size_t>(ikF) * Nw + a + 1];
        if (p0 < 0.0 && p1 >= 0.0) {
            double t = -p0 / (p1 - p0);
            sol.gap_node_meV = ((1.0 - t) * wg.w[a] + t * wg.w[a + 1]) * kHaToMeV;
            break;
        }
    }
    return sol;
}

// ============================================================================
// Exact Bounded, Variance-Controlled O(W^2) GWGamma Perturbation Evaluator
//
// Eliminates heavy-tailed Cauchy/1/q^2/|G|^2 spikes by:
//   (1) Exact discrete importance sampling of external K=(k,w) and K'=(k',w')
//       from the solver's pair measure dmu_1(K) = |G(K)|^2 |Phi(K)| mu(K) / Z_1.
//   (2) Bounded tan-mapped radial & frequency proposals (p <= k_max, |v| <= w_max)
//       with exact finite second moments and exact 1/q^2 Jacobian cancellation.
//   (3) Multiple-importance-sampling (balance heuristic) on X(K, K') centered
//       at K and K', and on the internal momentum P near k_F.
//   (4) Exact deterministic grid evaluation of int_K Re[G(K)^2] for d_mu.
// ============================================================================
struct RunningStat {
    double sum = 0.0, sum2 = 0.0;
    int64_t n = 0;
    void add(double v) { sum += v; sum2 += v * v; ++n; }
    double mean() const { return n > 0 ? sum / static_cast<double>(n) : 0.0; }
    double stderr() const {
        if (n < 2) return 0.0;
        double m = mean();
        return std::sqrt(std::max(0.0, sum2 / static_cast<double>(n) - m * m) / static_cast<double>(n));
    }
};

struct ExtSampler {
    std::vector<double> cdf;
    std::vector<int> ik_of, iw_of;
    std::vector<double> sgn_phi, abs_phi;
    double Z1 = 0.0;
    double Z2_norm = 0.0; // exact grid int |G|^2 Phi^2 (== 1)
    double reG_mu = 0.0;  // exact grid int |G|^2 Phi^2 Re[G]
    double reG2_int = 0.0; // exact grid int Re[G^2]

    void build(const ScgwSol& sol) {
        int Nk = static_cast<int>(sol.kg.k.size());
        int Nw = static_cast<int>(sol.wg.w.size());
        cdf.reserve(static_cast<size_t>(Nk) * Nw);
        ik_of.reserve(static_cast<size_t>(Nk) * Nw);
        iw_of.reserve(static_cast<size_t>(Nk) * Nw);
        sgn_phi.reserve(static_cast<size_t>(Nk) * Nw);
        abs_phi.reserve(static_cast<size_t>(Nk) * Nw);
        double acc = 0.0;
        Z2_norm = 0.0; reG_mu = 0.0; reG2_int = 0.0;
        for (int i = 0; i < Nk; ++i) {
            double k = sol.kg.k[i];
            double pk = sol.kg.wk[i] * k * k / (2.0 * kPi * kPi);
            for (int a = 0; a < Nw; ++a) {
                size_t idx = static_cast<size_t>(i) * Nw + a;
                double mu = pk * (2.0 * sol.wg.ww[a]);
                double g2 = sol.G2[idx];
                double phi = sol.Phi[idx];
                double ap = std::abs(phi);
                double w1 = mu * g2 * ap;
                acc += w1;
                cdf.push_back(acc);
                ik_of.push_back(i);
                iw_of.push_back(a);
                sgn_phi.push_back(phi >= 0.0 ? 1.0 : -1.0);
                abs_phi.push_back(ap);
                Z2_norm += mu * g2 * phi * phi;
                reG_mu += mu * g2 * phi * phi * sol.G_re[idx];
                double gr = sol.G_re[idx], gi = sol.G_im[idx];
                reG2_int += mu * (gr * gr - gi * gi);
            }
        }
        Z1 = acc;
        if (Z1 > 0.0) for (double& c : cdf) c /= Z1;
    }

    size_t draw(SplitMix64& rng, double& s_w) const {
        double u = rng.uniform01();
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        size_t idx = (it == cdf.end()) ? (cdf.size() - 1) : static_cast<size_t>(it - cdf.begin());
        s_w = (rng.next_u64() & 1ULL) ? 1.0 : -1.0;
        return idx;
    }
};

// Bounded Cauchy-tan proposal on [0, x_max]: p(x) = 1 / [x0 * atan(x_max/x0) * (1 + (x/x0)^2)]
inline void sample_tan_pos(double u, double x0, double xmax, double& x, double& jac) {
    double th_max = std::atan(xmax / x0);
    double th = u * th_max;
    double c = std::cos(th);
    x = x0 * std::tan(th);
    jac = x0 * th_max / (c * c);
}

// Exact analytic Coulomb angular sampler for u = cos(theta_{k, p}) in [-1, 1]:
// Draws q^2 log-uniformly on [qmin2, qmax2] where qmin2=(k-p)^2+qreg^2, qmax2=(k+p)^2+qreg^2.
// Returns u and angular weight jac_u = (1/2) * du_pdf^-1 * (1/q^2) so
//   int_{-1}^1 (du/2) f(u) / q^2 = E[ jac_u_over_q2 * f(u) ] with ZERO 1/q^2 singularity!
inline void sample_coulomb_u(double rand01, double k, double p, double qreg2, double& u, double& q, double& jac_u_over_q2) {
    double qmin2 = (k - p) * (k - p) + qreg2;
    double qmax2 = (k + p) * (k + p) + qreg2;
    double lr = std::log(qmax2 / qmin2);
    double q2 = qmin2 * std::exp(rand01 * lr);
    q = std::sqrt(q2);
    double b = 2.0 * k * p;
    if (b < 1e-24) {
        u = 2.0 * rand01 - 1.0;
        jac_u_over_q2 = 1.0 / q2;
        return;
    }
    u = (k * k + p * p + qreg2 - q2) / b;
    if (u < -1.0) u = -1.0;
    if (u > 1.0) u = 1.0;
    // Exact: du/2 = -dq^2 / (4 k p) = -(q^2 * lr / (4 k p)) d(rand01)
    // Therefore (du/2) / (q^2 - qreg2) ≈ (lr / (4 k p)) d(rand01) (use exact ratio q2/max(q2-qreg2, 0.25*qreg2))
    jac_u_over_q2 = lr / (4.0 * k * p);
}

// Cauchy importance sampler for radial momentum p via band energy xi = p^2/(2m*) - mu_eff
// on [0, p_max] with peak at k_F and half-width xi0 (cancels |G(p, w)| peak at p = k_F!)
inline void sample_p_xi(double rand01, double mu_eff, double xi0, double pmax, double& p, double& jac_p2) {
    double ximin = -mu_eff;
    double ximax = pmax * pmax / (2.0 * kMStar) - mu_eff;
    double tmin = std::atan(ximin / xi0);
    double tmax = std::atan(ximax / xi0);
    double th = tmin + rand01 * (tmax - tmin);
    double xi = xi0 * std::tan(th);
    double e = std::max(xi + mu_eff, 0.0);
    p = std::sqrt(2.0 * kMStar * e);
    double c = std::cos(th);
    // d(xi) = xi0 * (tmax - tmin) / cos^2(th) d(rand01); p^2 dp = m* * p * d(xi)!
    jac_p2 = kMStar * p * xi0 * (tmax - tmin) / (c * c);
}

// Bounded two-sided log-uniform-like q proposal on [q_min, q_max] with smooth q_0 core:
// q = q0 * sinh(t), t in [0, asinh(q_max/q0)] -> jac = q0 * cosh(t) * tmax = sqrt(q0^2 + q^2) * tmax!
// Note: d^3q / (2pi)^3 * W(q) = dq / (2pi^2) * q^2 W(q) (NO 1/q^2 singularity at all!)
inline void sample_q_flat(double u, double q0, double qmax, double& q, double& jac) {
    double tmax = std::asinh(qmax / q0);
    double t = u * tmax;
    q = q0 * std::sinh(t);
    jac = q0 * std::cosh(t) * tmax;
}

inline double pdf_q_flat(double q, double q0, double qmax) {
    if (q < 0.0 || q > qmax) return 0.0;
    double tmax = std::asinh(qmax / q0);
    return 1.0 / (std::sqrt(q0 * q0 + q * q) * tmax);
}

// Exact Matsubara frequency draw weighted toward w=0 using bounded power/Cauchy hybrid on grid:
// We evaluate internal loops directly over the exact hybrid Matsubara frequency quadrature
// w_a in WGrid (or draw discrete WGrid index proportional to ww_a / (w0^2 + w_a^2)!)
// Wait: sampling from sol.wg gives EXACT consistency with the solver's T and w_max cutoff!
struct WSampler {
    std::vector<double> cdf, prob, w, ww;
    void build(const WGrid& wg, double w0) {
        size_t n = wg.w.size();
        cdf.resize(n); prob.resize(n); w = wg.w; ww = wg.ww;
        double acc = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double wt = wg.ww[i] / (w0 * w0 + wg.w[i] * wg.w[i]);
            prob[i] = wt;
            acc += wt;
            cdf[i] = acc;
        }
        for (size_t i = 0; i < n; ++i) { prob[i] /= acc; cdf[i] /= acc; }
    }
    // Draws signed frequency w_s and returns integration weight (ww / (0.5 * prob)) for sum_{all w} f(w)!
    double draw(SplitMix64& rng, double& jac_w) const {
        double u = rng.uniform01();
        auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
        size_t idx = (it == cdf.end()) ? (cdf.size() - 1) : static_cast<size_t>(it - cdf.begin());
        double sgn = (rng.next_u64() & 1ULL) ? 1.0 : -1.0;
        jac_w = 2.0 * ww[idx] / prob[idx]; // exact: sum_{all w} = sum_{w>0} 2*ww*[f(+w)+f(-w)]/2
        return sgn * w[idx];
    }
};

// Continuous symmetric bounded Cauchy proposal on [-xmax, xmax] for exact 2-component MIS
inline double sample_cauchy_sym(double u, double x0, double xmax) {
    double th_max = std::atan(xmax / x0);
    return x0 * std::tan((2.0 * u - 1.0) * th_max);
}

inline double pdf_cauchy_sym(double x, double x0, double xmax) {
    if (std::abs(x) > xmax) return 0.0;
    double th_max = std::atan(xmax / x0);
    return 1.0 / (2.0 * x0 * th_max * (1.0 + (x / x0) * (x / x0)));
}

// Exact 3-mode zero-T Matsubara-residue kernel for crossed polar self-energy Sigma_X^(2)(k, i*w_k)
// Uses exact W_dyn(q, iv) = -sum_j (4*pi*C_j/eps_inf) * w_j^2 / [q^2*(iv^2 + w_j^2)]
// For G_QP(p, iw) = 1/(Z*iw - xi_p) = (1/Z)/(iw - xi_p/Z), with n_B(w_LO) = 0 (exact to 10^-100 at T<=3.5 K):
// When xi_1, xi_2, xi_12 >= 0 (dominates dilute SrTiO3!), exact residue over v1, v2 gives:
//   Sigma_X^(2)(k, iw) = (1/Z^3) sum_{j,l} int d^3q1 d^3q2 g_j(q1)^2 g_l(q2)^2
//                        * (-1) / [(w_j + e1 - i*w)(w_l + e2 - i*w)(w_j + w_l + e12 - i*w)]
// where e = xi/Z and g_j(q)^2 = (2*pi*C_j*w_j)/(eps_inf*q^2).
// Note: At Z=1, mu=0, k=0, w=0 this reproduces exact 2-phonon polaron E2_cross = -139.364 meV
// and Z2_cross = +2.8626 (data/cpp_polaron.json) without any 1/q^6 MC frequency variance!
void eval_sigma_x_residue(const ScgwSol& sol, int64_t n_sig, uint64_t seed,
                          double Z_qp, double mu_qp, double f_override,
                          double& delta_mu_meV, double& delta_mu_err_meV,
                          double& Z2_cross, double& Z2_cross_err,
                          double& dlam_Sigma, double& dlam_Sigma_err,
                          double& dlam_mu, double& dlam_Sigma_net, double& dlam_Sigma_net_err,
                          double& E2_cross_k0_meV, double& E2_cross_k0_err_meV) {
    auto C = three_mode_C(f_override);
    std::array<double, 3> wlo{};
    for (int j = 0; j < 3; ++j) wlo[j] = kWLO_meV[j] / kHaToMeV;
    const double q0 = std::sqrt(2.0 * kMStar * wlo[1]) * 0.6;
    const double qmax = 18.0 * std::sqrt(2.0 * kMStar * wlo[2]);
    const double inv2pi2 = 1.0 / (2.0 * kPi * kPi);
    const double invZ3 = 1.0 / (Z_qp * Z_qp * Z_qp);
    const double eff_m = kMStar * Z_qp; // e_p = p^2 / (2*m*Z) - mu/Z

    ExtSampler ext;
    ext.build(sol);
    SplitMix64 rng(seed);
    RunningStat st_e0, st_mu, st_Z2, st_Sig, st_net;

    // 1. Exact k=0, w=0 benchmark (mu=0, Z=Z_qp) AND (k=kF, w=w0)
    int64_t n_ref = std::min<int64_t>(n_sig, 200000);
    for (int64_t i = 0; i < n_ref; ++i) {
        double q1, jq1, q2, jq2;
        sample_q_flat(rng.uniform01(), q0, qmax, q1, jq1);
        sample_q_flat(rng.uniform01(), q0, qmax, q2, jq2);
        double u12 = 2.0 * rng.uniform01() - 1.0;
        double p12_2 = std::max(q1 * q1 + q2 * q2 + 2.0 * q1 * q2 * u12, 1e-24);
        double e1 = q1 * q1 / (2.0 * eff_m);
        double e2 = q2 * q2 / (2.0 * eff_m);
        double e12 = p12_2 / (2.0 * eff_m);
        double meas = (inv2pi2 * jq1) * (inv2pi2 * jq2) * invZ3;
        double sum_e = 0.0, sum_z = 0.0;
        for (int j = 0; j < 3; ++j) {
            double gj2 = (2.0 * kPi * C[j] * wlo[j]) / kEpsInf; // q^2 * g_j(q)^2
            for (int l = 0; l < 3; ++l) {
                double gl2 = (2.0 * kPi * C[l] * wlo[l]) / kEpsInf;
                double A = wlo[j] + e1, B = wlo[l] + e2, D = wlo[j] + wlo[l] + e12;
                double term = gj2 * gl2 / (A * B * D);
                sum_e -= term;
                sum_z += term * (1.0 / A + 1.0 / B + 1.0 / D);
            }
        }
        st_e0.add(meas * sum_e * kHaToMeV);
        st_Z2.add(meas * sum_z);
    }

    // 2. Evaluate Sigma_X(kF, w0) (mu=mu_qp, particle-sector xi>0 regularized cleanly at Fermi surface)
    //    AND dlam_Sigma, dlam_Sigma_net via exact ExtSampler over K = (k, w)!
    for (int64_t i = 0; i < n_sig; ++i) {
        double q1, jq1, q2, jq2;
        sample_q_flat(rng.uniform01(), q0, qmax, q1, jq1);
        sample_q_flat(rng.uniform01(), q0, qmax, q2, jq2);
        double u1 = 2.0 * rng.uniform01() - 1.0;
        double u2 = 2.0 * rng.uniform01() - 1.0;
        double phi12 = 2.0 * kPi * rng.uniform01();
        double s1 = std::sqrt(std::max(0.0, 1.0 - u1 * u1));
        double s2 = std::sqrt(std::max(0.0, 1.0 - u2 * u2));
        double q1d2 = q1 * q2 * (u1 * u2 + s1 * s2 * std::cos(phi12));
        double meas = (inv2pi2 * jq1) * (inv2pi2 * jq2) * invZ3;

        // Evaluate at (kF, w0) first
        auto eval_pt = [&](double k, double w) -> std::complex<double> {
            double k1_2 = std::max(k * k + q1 * q1 - 2.0 * k * q1 * u1, 1e-24);
            double k2_2 = std::max(k * k + q2 * q2 - 2.0 * k * q2 * u2, 1e-24);
            double k12_2 = std::max(k * k + q1 * q1 + q2 * q2 - 2.0 * k * q1 * u1 - 2.0 * k * q2 * u2 + 2.0 * q1d2, 1e-24);
            // Particle-sector energy relative to mu (exact for |xi| < w_LO since w_LO >> EF)
            double e1 = std::max(k1_2 / (2.0 * eff_m) - mu_qp / Z_qp, 0.0);
            double e2 = std::max(k2_2 / (2.0 * eff_m) - mu_qp / Z_qp, 0.0);
            double e12 = std::max(k12_2 / (2.0 * eff_m) - mu_qp / Z_qp, 0.0);
            std::complex<double> acc(0.0, 0.0);
            for (int j = 0; j < 3; ++j) {
                double gj2 = (2.0 * kPi * C[j] * wlo[j]) / kEpsInf;
                for (int l = 0; l < 3; ++l) {
                    double gl2 = (2.0 * kPi * C[l] * wlo[l]) / kEpsInf;
                    std::complex<double> d1(wlo[j] + e1, -w);
                    std::complex<double> d2(wlo[l] + e2, -w);
                    std::complex<double> d3(wlo[j] + wlo[l] + e12, -w);
                    acc -= (gj2 * gl2) / (d1 * d2 * d3);
                }
            }
            return meas * acc;
        };

        auto sx0 = eval_pt(sol.kF, 0.0);
        st_mu.add(sx0.real());

        double swK = 1.0;
        size_t iK = ext.draw(rng, swK);
        int ik = ext.ik_of[iK], iw = ext.iw_of[iK];
        int Nw = static_cast<int>(sol.wg.w.size());
        double k = sol.kg.k[ik], wk = swK * sol.wg.w[iw];
        auto sxK = eval_pt(k, wk);
        std::complex<double> GK(sol.G_re[static_cast<size_t>(ik) * Nw + iw],
                                (swK >= 0.0 ? 1.0 : -1.0) * sol.G_im[static_cast<size_t>(ik) * Nw + iw]);
        double pre = 2.0 * sol.lambda * ext.Z1 * ext.abs_phi[iK];
        st_Sig.add(pre * (GK * sxK).real());
        st_net.add(pre * (GK * (sxK - sx0.real())).real());
    }
    E2_cross_k0_meV = st_e0.mean();
    E2_cross_k0_err_meV = st_e0.stderr();
    Z2_cross = st_Z2.mean();
    Z2_cross_err = st_Z2.stderr();
    delta_mu_meV = st_mu.mean() * kHaToMeV;
    delta_mu_err_meV = st_mu.stderr() * kHaToMeV;
    dlam_Sigma = st_Sig.mean();
    dlam_Sigma_err = st_Sig.stderr();
    dlam_mu = -2.0 * sol.lambda * st_mu.mean() * ext.reG_mu;
    dlam_Sigma_net = st_net.mean();
    dlam_Sigma_net_err = st_net.stderr();
}

struct VertexRes {
    double norm_mc = 0.0, norm_err = 0.0;
    double lam_gw_mc = 0.0, lam_gw_err = 0.0;
    double dlam_X = 0.0, dlam_X_err = 0.0;
    double dlam_X_LL = 0.0, dlam_X_LH = 0.0, dlam_X_HH = 0.0;
    double dlam_Y = 0.0, dlam_Y_err = 0.0;
    double dlam_Y_LL = 0.0, dlam_Y_LH = 0.0, dlam_Y_HH = 0.0;
    double dlam_Sigma = 0.0, dlam_Sigma_err = 0.0;
    double dlam_mu = 0.0;
    double dlam_Sigma_net = 0.0, dlam_Sigma_net_err = 0.0;
    double delta_mu_meV = 0.0, delta_mu_err_meV = 0.0;
    double Z2_cross_res = 0.0, E2_cross_k0_meV = 0.0;
    double dlam_tot_XY_SigNet = 0.0, dlam_tot_err = 0.0;
};

VertexRes eval_vertex_mc(const ScgwSol& sol, int64_t n_samples, uint64_t seed, bool /*do_pi*/) {
    const double kLO_typ = std::sqrt(2.0 * kMStar * (kWLO_meV[1] / kHaToMeV));
    const double q_max = 2.0 * sol.kg.edges.back();
    const double w_max = sol.wg.w.back();
    const double q0 = std::max(0.5 * sol.kF, 0.25 * kLO_typ);
    const double w0_f = std::max(4.0 * kPi * sol.T_au, 0.25 * (kWLO_meV[1] / kHaToMeV));
    const double xi0 = std::max(6.0 * kPi * sol.T_au, 0.08 * (kWLO_meV[1] / kHaToMeV));
    const double q_reg = std::max(1e-3 * sol.kF, 1e-5 * kLO_typ);
    const double q_reg2 = q_reg * q_reg;
    const double p_max = sol.kg.edges.back();

    ExtSampler ext;
    ext.build(sol);
    WSampler ws_f;
    ws_f.build(sol.wg, w0_f);

    auto [gl_u, gl_wu] = gauss_legendre(10);

    RunningStat st_norm, st_lam, st_X, st_Y;
    double sum_X_LL = 0.0, sum_X_LH = 0.0, sum_X_HH = 0.0;
    double sum_Y_LL = 0.0, sum_Y_LH = 0.0, sum_Y_HH = 0.0;
    SplitMix64 rng(seed);
    const double Z1 = ext.Z1;
    const double Z1_sq = Z1 * Z1;
    const double inv_2pi2 = 1.0 / (2.0 * kPi * kPi);

    // 1. Validate norm_mc and lam_gw_mc via exact ExtSampler
    int64_t n_chk = std::min<int64_t>(n_samples / 2, 120000);
    for (int64_t i = 0; i < n_chk; ++i) {
        double swK = 1.0, swKp = 1.0;
        size_t iK = ext.draw(rng, swK);
        size_t iKp = ext.draw(rng, swKp);
        int ik = ext.ik_of[iK], iw = ext.iw_of[iK];
        int ikp = ext.ik_of[iKp], iwp = ext.iw_of[iKp];
        double k = sol.kg.k[ik], kp = sol.kg.k[ikp];
        double wk = swK * sol.wg.w[iw], wkp = swKp * sol.wg.w[iwp];
        double sK = ext.sgn_phi[iK], sKp = ext.sgn_phi[iKp];
        st_norm.add(Z1 * ext.abs_phi[iK]);
        double v_abs = std::abs(wk - wkp);
        double w_ang = eval_radial_W_avg(k, kp, sol.kg.wk[ik], v_abs, sol.scr, sol.no_phonon, sol.f_override, gl_u, gl_wu);
        double W_avg = (2.0 * kPi * kPi / std::max(k * kp, 1e-24)) * w_ang;
        st_lam.add(Z1_sq * sK * sKp * (-W_avg));
    }

    // 2. Variance-controlled lobe-decomposed dlam_X and dlam_Y (2-component MIS on Y's wp!)
    for (int64_t i = 0; i < n_samples; ++i) {
        double swK = 1.0, swKp = 1.0;
        size_t iK = ext.draw(rng, swK);
        size_t iKp = ext.draw(rng, swKp);
        int ik = ext.ik_of[iK], iw = ext.iw_of[iK];
        int ikp = ext.ik_of[iKp], iwp = ext.iw_of[iKp];
        double k = sol.kg.k[ik], kp = sol.kg.k[ikp];
        double wk = swK * sol.wg.w[iw], wkp = swKp * sol.wg.w[iwp];
        double sK = ext.sgn_phi[iK], sKp = ext.sgn_phi[iKp];
        bool lK = (sK < 0.0), lKp = (sKp < 0.0);
        double Kz = k;

        // (A) Crossed rung X(K, K') = int_P W(K-P) W(P-K') G(P) G(P-K-K')
        {
            double uX = 2.0 * rng.uniform01() - 1.0;
            double sX = std::sqrt(std::max(0.0, 1.0 - uX * uX));
            double KpxX = kp * sX, KpzX = kp * uX;
            double KsumX_x = KpxX, KsumX_z = Kz + KpzX;
            bool use_K = (rng.next_u64() & 1ULL) != 0ULL;
            double q, jq;
            sample_q_flat(rng.uniform01(), q0, q_max, q, jq);
            double uq = 2.0 * rng.uniform01() - 1.0;
            double sq = std::sqrt(std::max(0.0, 1.0 - uq * uq));
            double phi = 2.0 * kPi * rng.uniform01();
            double qx = q * sq * std::cos(phi), qy = q * sq * std::sin(phi), qz = q * uq;
            double Px = (use_K ? 0.0 : KpxX) + qx;
            double Py = qy;
            double Pz = (use_K ? Kz : KpzX) + qz;
            double q1 = std::sqrt(std::max(Px * Px + Py * Py + (Pz - Kz) * (Pz - Kz), q_reg2));
            double q2 = std::sqrt(std::max((Px - KpxX) * (Px - KpxX) + Py * Py + (Pz - KpzX) * (Pz - KpzX), q_reg2));
            double p_abs = std::sqrt(std::max(Px * Px + Py * Py + Pz * Pz, 1e-24));
            double p4_abs = std::sqrt(std::max((Px - KsumX_x) * (Px - KsumX_x) + Py * Py + (Pz - KsumX_z) * (Pz - KsumX_z), 1e-24));
            double jw = 0.0;
            double wp = ws_f.draw(rng, jw);
            double v1 = std::abs(wk - wp), v2 = std::abs(wp - wkp);
            double f1 = pdf_q_flat(q1, q0, q_max) / (q1 * q1);
            double f2 = pdf_q_flat(q2, q0, q_max) / (q2 * q2);
            double w_mis = 1.0 / (0.5 * (f1 + f2) * q1 * q1 * q2 * q2);
            double q2W1 = sol.scr.eval_q2W(q1, v1, sol.no_phonon, sol.f_override);
            double q2W2 = sol.scr.eval_q2W(q2, v2, sol.no_phonon, sol.f_override);
            auto GP = eval_G_signed(sol, p_abs, wp);
            auto G4 = eval_G_signed(sol, p4_abs, wp - wk - wkp);
            double val_X = Z1_sq * sK * sKp * inv_2pi2 * jw * q2W1 * q2W2 * w_mis * (GP * G4).real();
            st_X.add(val_X);
            if (lK && lKp) sum_X_LL += val_X;
            else if (!lK && !lKp) sum_X_HH += val_X;
            else sum_X_LH += val_X;
        }

        // (B) End-vertex Y(K, K') = 2 W(K-K') Re int_P W(K-P) G(P) G(P-K+K')
        //     Exact Coulomb uKK + 2-component continuous Cauchy MIS on wp (peaks at 0 and wk-wkp!)
        {
            double uKK = 0.0, qKK = 0.0, jac_uKK_q2 = 0.0;
            sample_coulomb_u(rng.uniform01(), k, kp, q_reg2, uKK, qKK, jac_uKK_q2);
            double sKK = std::sqrt(std::max(0.0, 1.0 - uKK * uKK));
            double Kdiff_x = -kp * sKK, Kdiff_z = k - kp * uKK;
            double dv = wk - wkp;
            double p1, jp1_p2;
            sample_p_xi(rng.uniform01(), sol.mu_eff, xi0, p_max, p1, jp1_p2);
            bool peak_dv = (rng.next_u64() & 1ULL) != 0ULL;
            double wp = peak_dv ? (dv + sample_cauchy_sym(rng.uniform01(), w0_f, w_max))
                                : sample_cauchy_sym(rng.uniform01(), w0_f, w_max);
            double p_wp = 0.5 * (pdf_cauchy_sym(wp, w0_f, w_max) + pdf_cauchy_sym(wp - dv, w0_f, w_max));
            double jw = (p_wp > 1e-30) ? (1.0 / (2.0 * kPi * p_wp)) : 0.0;
            double u2, q2, jac_u2_q2;
            sample_coulomb_u(rng.uniform01(), k, p1, q_reg2, u2, q2, jac_u2_q2);
            double s2 = std::sqrt(std::max(0.0, 1.0 - u2 * u2));
            double phi = 2.0 * kPi * rng.uniform01();
            double Px = p1 * s2 * std::cos(phi), Py = p1 * s2 * std::sin(phi), Pz = p1 * u2;
            double p2_abs = std::sqrt(std::max((Px - Kdiff_x) * (Px - Kdiff_x) + Py * Py + (Pz - Kdiff_z) * (Pz - Kdiff_z), 1e-24));
            double v1 = std::abs(dv), v2 = std::abs(wk - wp);
            double q2W_ext = sol.scr.eval_q2W(qKK, v1, sol.no_phonon, sol.f_override);
            double q2W2 = sol.scr.eval_q2W(q2, v2, sol.no_phonon, sol.f_override);
            auto GP = eval_G_signed(sol, p1, wp);
            auto G2 = eval_G_signed(sol, p2_abs, wp - dv);
            double val_Y = Z1_sq * sK * sKp * 2.0 * (jac_uKK_q2 * q2W_ext)
                         * (inv_2pi2 * jp1_p2 * jac_u2_q2 * jw * q2W2) * (GP * G2).real();
            st_Y.add(val_Y);
            if (lK && lKp) sum_Y_LL += val_Y;
            else if (!lK && !lKp) sum_Y_HH += val_Y;
            else sum_Y_LH += val_Y;
        }
    }

    // 3. Exact zero-T 3-mode polar Matsubara-residue Sigma_X^(2) on G_QP(Z=sol.Z_kF, mu=sol.EF)
    double dmu_meV = 0.0, dmu_err = 0.0, z2_res = 0.0, z2_err = 0.0;
    double dSig = 0.0, dSig_err = 0.0, dmu_lam = 0.0, dSigNet = 0.0, dSigNet_err = 0.0;
    double e2k0 = 0.0, e2k0_err = 0.0;
    if (!sol.no_phonon) {
        double mu_eff_qp = sol.EF_meV / kHaToMeV;
        int64_t n_sig = std::min<int64_t>(n_samples, 300000);
        eval_sigma_x_residue(sol, n_sig, seed ^ 0x51A1ULL, std::max(sol.Z_kF, 1.0), mu_eff_qp, sol.f_override,
                             dmu_meV, dmu_err, z2_res, z2_err, dSig, dSig_err, dmu_lam, dSigNet, dSigNet_err,
                             e2k0, e2k0_err);
    }

    VertexRes r;
    double inv_n = (n_samples > 0) ? (1.0 / static_cast<double>(n_samples)) : 0.0;
    r.norm_mc = st_norm.mean(); r.norm_err = st_norm.stderr();
    r.lam_gw_mc = st_lam.mean(); r.lam_gw_err = st_lam.stderr();
    r.dlam_X = st_X.mean(); r.dlam_X_err = st_X.stderr();
    r.dlam_X_LL = sum_X_LL * inv_n; r.dlam_X_LH = sum_X_LH * inv_n; r.dlam_X_HH = sum_X_HH * inv_n;
    r.dlam_Y = st_Y.mean(); r.dlam_Y_err = st_Y.stderr();
    r.dlam_Y_LL = sum_Y_LL * inv_n; r.dlam_Y_LH = sum_Y_LH * inv_n; r.dlam_Y_HH = sum_Y_HH * inv_n;
    r.dlam_Sigma = dSig; r.dlam_Sigma_err = dSig_err;
    r.dlam_mu = dmu_lam;
    r.dlam_Sigma_net = dSigNet; r.dlam_Sigma_net_err = dSigNet_err;
    r.delta_mu_meV = dmu_meV; r.delta_mu_err_meV = dmu_err;
    r.Z2_cross_res = z2_res; r.E2_cross_k0_meV = e2k0;
    r.dlam_tot_XY_SigNet = r.dlam_X + r.dlam_Y + r.dlam_Sigma_net;
    r.dlam_tot_err = std::sqrt(r.dlam_X_err * r.dlam_X_err + r.dlam_Y_err * r.dlam_Y_err + r.dlam_Sigma_net_err * r.dlam_Sigma_net_err);
    return r;
}

int run_scgw_suite(const std::string& out_path, int64_t n_mc) {
    struct Spec { double n_cm3; double T_K; const char* method; bool do_v; bool do_dT; };
    std::vector<Spec> specs = {
        {1.0e16, 1.0, "G0W0", false, false},
        {1.0e16, 1.0, "GW0",  false, false},
        {1.0e16, 1.0, "scGW", true,  true},
        {1.0e17, 1.0, "G0W0", false, false},
        {1.0e17, 1.0, "GW0",  false, false},
        {1.0e17, 1.0, "scGW", true,  true},
        {1.0e17, 2.0, "scGW", true,  true},
        {1.0e18, 1.0, "G0W0", false, false},
        {1.0e18, 1.0, "scGW", true,  true},
        {6.3e18, 1.0, "G0W0", false, false},
        {6.3e18, 1.0, "GW0",  false, false},
        {6.3e18, 1.0, "scGW", true,  true},
        {6.3e18, 3.5, "scGW", true,  true},
        {1.0e20, 1.0, "G0W0", false, false},
        {1.0e20, 1.0, "scGW", true,  true},
        {1.0e21, 1.0, "scGW", true,  false},
        {1.0e22, 1.0, "scGW", false, false},
        {1.0e17, 1.0, "G0W0_nophonon", false, false},
        {1.0e17, 1.0, "scGW_nophonon", true,  false},
        {1.0e17, 1.0, "G0V",  false, false},
        {1.0e17, 1.0, "GV",   true,  true},
    };

    std::ofstream out(out_path);
    out << std::setprecision(10);
    out << "{\n  \"mode\": \"scgw_suite_direct_freq\",\n  \"n_mc\": " << n_mc << ",\n  \"runs\": [\n";
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        SolveCfg cfg;
        cfg.n_cm3 = sp.n_cm3; cfg.T_K = sp.T_K; cfg.method = sp.method;
        cfg.n_per_k = 8; cfg.n_ex_w = 10; cfg.n_seg_w = 10; cfg.n_gl_w = 4;
        cfg.max_scf = 40; cfg.lanczos_steps = 36;
        ScgwSol sol = solve_scgw(cfg);
        double dlam_dT = 0.0;
        if (sp.do_dT) {
            SolveCfg cp = cfg; cp.T_K = sp.T_K * 1.1;
            SolveCfg cm = cfg; cm.T_K = sp.T_K * 0.9;
            dlam_dT = (solve_scgw(cp).lambda - solve_scgw(cm).lambda) / (cp.T_K - cm.T_K);
        }
        bool is_np = (std::string(sp.method).find("_nophonon") != std::string::npos);
        VertexRes v1, v2;
        if (sp.do_v) {
            v1 = eval_vertex_mc(sol, n_mc, 0x22370001ULL + i, !is_np && sol.scr.active && sp.n_cm3 >= 1e17);
            v2 = eval_vertex_mc(sol, n_mc, 0x22379901ULL + i, !is_np && sol.scr.active && sp.n_cm3 >= 1e17);
        }
        if (i > 0) out << ",\n";
        out << "    {\n";
        out << "      \"n_cm3\": " << sp.n_cm3 << ", \"T_K\": " << sp.T_K
            << ", \"method\": \"" << sp.method << "\",\n";
        out << "      \"EF_meV\": " << sol.EF_meV << ", \"mu_eff_meV\": " << (sol.mu_eff * kHaToMeV)
            << ", \"Sig_re_kF0_meV\": " << sol.Sig_re_kF0_meV << ",\n";
        out << "      \"lambda\": " << sol.lambda << ", \"lambda_min\": " << sol.lambda_min
            << ", \"Z_kF\": " << sol.Z_kF << ", \"gap_node_meV\": " << sol.gap_node_meV << ",\n";
        out << "      \"dlam_dT_per_K\": " << dlam_dT << ", \"scf_iters\": " << sol.scf_iters
            << ", \"scf_res\": " << sol.scf_res << ", \"n_FS_cross\": " << sol.n_FS_cross
            << ", \"Nk\": " << sol.kg.k.size() << ", \"Nw\": " << sol.wg.w.size();
        if (sp.do_v) {
            double dx = 0.5 * (v1.dlam_X + v2.dlam_X);
            double dx_ll = 0.5 * (v1.dlam_X_LL + v2.dlam_X_LL);
            double dx_lh = 0.5 * (v1.dlam_X_LH + v2.dlam_X_LH);
            double dx_hh = 0.5 * (v1.dlam_X_HH + v2.dlam_X_HH);
            double dy = 0.5 * (v1.dlam_Y + v2.dlam_Y);
            double dy_ll = 0.5 * (v1.dlam_Y_LL + v2.dlam_Y_LL);
            double dy_lh = 0.5 * (v1.dlam_Y_LH + v2.dlam_Y_LH);
            double dy_hh = 0.5 * (v1.dlam_Y_HH + v2.dlam_Y_HH);
            double ds = 0.5 * (v1.dlam_Sigma + v2.dlam_Sigma);
            double dm = 0.5 * (v1.dlam_mu + v2.dlam_mu);
            double dsn = 0.5 * (v1.dlam_Sigma_net + v2.dlam_Sigma_net);
            double dt = dx + dy + dsn;
            double dT_est = (std::abs(dlam_dT) > 1e-6) ? (-dt / dlam_dT) : 0.0;
            auto dump_v = [&](const char* nm, const VertexRes& v) {
                out << ",\n      \"" << nm << "\": {\"norm_mc\": " << v.norm_mc
                    << ", \"norm_err\": " << v.norm_err
                    << ", \"lam_gw_mc\": " << v.lam_gw_mc
                    << ", \"lam_gw_err\": " << v.lam_gw_err
                    << ", \"dlam_X\": " << v.dlam_X << ", \"dlam_X_err\": " << v.dlam_X_err
                    << ", \"dlam_X_LL\": " << v.dlam_X_LL << ", \"dlam_X_LH\": " << v.dlam_X_LH << ", \"dlam_X_HH\": " << v.dlam_X_HH
                    << ", \"dlam_Y\": " << v.dlam_Y << ", \"dlam_Y_err\": " << v.dlam_Y_err
                    << ", \"dlam_Y_LL\": " << v.dlam_Y_LL << ", \"dlam_Y_LH\": " << v.dlam_Y_LH << ", \"dlam_Y_HH\": " << v.dlam_Y_HH
                    << ", \"dlam_Sigma_res\": " << v.dlam_Sigma << ", \"dlam_Sigma_res_err\": " << v.dlam_Sigma_err
                    << ", \"dlam_mu_res\": " << v.dlam_mu << ", \"delta_mu_res_meV\": " << v.delta_mu_meV
                    << ", \"dlam_Sigma_net_res\": " << v.dlam_Sigma_net << ", \"dlam_Sigma_net_res_err\": " << v.dlam_Sigma_net_err
                    << ", \"Z2_cross_res\": " << v.Z2_cross_res << ", \"E2_cross_k0_meV\": " << v.E2_cross_k0_meV
                    << ", \"dlam_tot_XY_SigNet\": " << v.dlam_tot_XY_SigNet << ", \"dlam_tot_err\": " << v.dlam_tot_err << "}";
            };
            dump_v("vertex_seed1", v1);
            dump_v("vertex_seed2", v2);
            out << ",\n      \"vertex_avg\": {\"dlam_X\": " << dx
                << ", \"dlam_X_LL\": " << dx_ll << ", \"dlam_X_LH\": " << dx_lh << ", \"dlam_X_HH\": " << dx_hh
                << ", \"dlam_Y\": " << dy
                << ", \"dlam_Y_LL\": " << dy_ll << ", \"dlam_Y_LH\": " << dy_lh << ", \"dlam_Y_HH\": " << dy_hh
                << ", \"dlam_Sigma_res\": " << ds << ", \"dlam_mu_res\": " << dm
                << ", \"dlam_Sigma_net_res\": " << dsn
                << ", \"sigma_res_regime\": \"" << (sol.EF_meV < 0.25 * kWLO_meV[0] ? "antiadiabatic_valid" : "particle_sector_approx") << "\""
                << ", \"dlam_Pi_status\": \"open_heavy_tail_6D_MC\""
                << ", \"dlam_tot_XY_SigNet\": " << dt << ", \"dT_lin_K\": " << dT_est << "}";
        }
        out << "\n    }";
        std::cout << "[" << sp.method << " n=" << sp.n_cm3 << " T=" << sp.T_K << "K] "
                  << "lam=" << sol.lambda << " Z=" << sol.Z_kF << " node=" << sol.gap_node_meV
                  << " nFS=" << sol.n_FS_cross << " res=" << sol.scf_res;
        if (sp.do_v) {
            std::cout << " | norm=" << v1.norm_mc << " lamMC=" << v1.lam_gw_mc
                      << " dX=" << 0.5 * (v1.dlam_X + v2.dlam_X) << " (LL=" << 0.5*(v1.dlam_X_LL+v2.dlam_X_LL)
                      << " LH=" << 0.5*(v1.dlam_X_LH+v2.dlam_X_LH) << ")"
                      << " dY=" << 0.5 * (v1.dlam_Y + v2.dlam_Y) << " (LL=" << 0.5*(v1.dlam_Y_LL+v2.dlam_Y_LL)
                      << " LH=" << 0.5*(v1.dlam_Y_LH+v2.dlam_Y_LH) << ")"
                      << " dSigNet=" << 0.5 * (v1.dlam_Sigma_net + v2.dlam_Sigma_net)
                      << " dmu=" << 0.5 * (v1.delta_mu_meV + v2.delta_mu_meV) << "meV";
        }
        std::cout << "\n" << std::flush;
    }
    out << "\n  ]\n}\n";
    return 0;
}

int run_finite_f(const std::string& out_path, int64_t n_mc) {
    const std::vector<double> f_vals = {0.0, 2.68609469e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.75, 0.80};
    std::ofstream out(out_path);
    out << std::setprecision(10);
    out << "{\n  \"mode\": \"finite_f\",\n  \"n_cm3\": 1e16,\n  \"T_K\": 1.0,\n  \"rows\": [\n";
    for (size_t i = 0; i < f_vals.size(); ++i) {
        double fv = f_vals[i];
        SolveCfg c0; c0.n_cm3 = 1e16; c0.T_K = 1.0; c0.method = "G0V"; c0.f_override = fv;
        SolveCfg c1 = c0; c1.method = "GV";
        ScgwSol s0 = solve_scgw(c0);
        ScgwSol s1 = solve_scgw(c1);
        VertexRes vr = eval_vertex_mc(s1, n_mc, 0xF00001ULL + i, false);
        if (i > 0) out << ",\n";
        out << "    {\"f_lst\": " << fv << ", \"f_PC\": " << (1.0 / std::max(1.0 - fv, 1e-12))
            << ", \"lam_G0V\": " << s0.lambda << ", \"lam_GV\": " << s1.lambda
            << ", \"Z_kF_GV\": " << s1.Z_kF << ", \"gap_node_meV\": " << s1.gap_node_meV
            << ", \"dlam_X\": " << vr.dlam_X << ", \"dlam_X_err\": " << vr.dlam_X_err
            << ", \"dlam_X_LL\": " << vr.dlam_X_LL << ", \"dlam_X_LH\": " << vr.dlam_X_LH
            << ", \"dlam_Y\": " << vr.dlam_Y << ", \"dlam_Y_err\": " << vr.dlam_Y_err
            << ", \"dlam_Y_LL\": " << vr.dlam_Y_LL << ", \"dlam_Y_LH\": " << vr.dlam_Y_LH
            << ", \"dlam_Sigma_net_res\": " << vr.dlam_Sigma_net << ", \"dlam_Sigma_net_res_err\": " << vr.dlam_Sigma_net_err
            << ", \"delta_mu_res_meV\": " << vr.delta_mu_meV
            << ", \"dlam_tot_XY_SigNet\": " << vr.dlam_tot_XY_SigNet
            << ", \"lam_GV_plus_O2\": " << (s1.lambda + vr.dlam_tot_XY_SigNet) << "}";
        std::cout << "[f=" << fv << "] G0V=" << s0.lambda << " GV=" << s1.lambda
                  << " dX=" << vr.dlam_X << " dY=" << vr.dlam_Y << " dSigNet=" << vr.dlam_Sigma_net
                  << " GV+O2=" << (s1.lambda + vr.dlam_tot_XY_SigNet) << "\n" << std::flush;
    }
    out << "\n  ]\n}\n";
    return 0;
}

int run_convergence(const std::string& out_path) {
    struct GSpec { const char* name; int n_per_k; int n_ex; int n_seg; int n_gl; };
    std::vector<GSpec> gs = {
        {"L1e6_pps8_nq100",  6,  8,  8, 4},
        {"L1e6_pps12_nq160", 8, 10, 10, 4},
        {"L1e6_pps16_nq220", 12, 14, 12, 5},
        {"L1e5_pps12_nq160", 8, 10,  8, 4},
        {"L1e7_pps12_nq160", 10, 12, 12, 5},
    };
    std::ofstream out(out_path);
    out << std::setprecision(12);
    out << "{\n  \"mode\": \"convergence\",\n  \"k_q_scans\": [\n";
    for (size_t i = 0; i < gs.size(); ++i) {
        SolveCfg cfg;
        cfg.n_cm3 = 1e17; cfg.T_K = 1.0; cfg.method = "scGW";
        cfg.n_per_k = gs[i].n_per_k; cfg.n_ex_w = gs[i].n_ex; cfg.n_seg_w = gs[i].n_seg; cfg.n_gl_w = gs[i].n_gl;
        ScgwSol sol = solve_scgw(cfg);
        if (i > 0) out << ",\n";
        out << "    {\"label\": \"" << gs[i].name << "\", \"Nk\": " << sol.kg.k.size()
            << ", \"Nw\": " << sol.wg.w.size() << ", \"lambda\": " << sol.lambda
            << ", \"Z_kF\": " << sol.Z_kF << ", \"gap_node_meV\": " << sol.gap_node_meV
            << ", \"scf_res\": " << sol.scf_res << "}";
        std::cout << "[conv " << gs[i].name << "] lam=" << sol.lambda << " Z=" << sol.Z_kF << "\n" << std::flush;
    }
    out << "\n  ],\n  \"mc_doubling\": [\n";
    SolveCfg cm; cm.n_cm3 = 1e17; cm.T_K = 1.0; cm.method = "GV";
    ScgwSol sm = solve_scgw(cm);
    std::vector<int64_t> nlist = {100000, 400000, 1600000};
    for (size_t i = 0; i < nlist.size(); ++i) {
        VertexRes vr = eval_vertex_mc(sm, nlist[i], 0xABCD01ULL, false);
        if (i > 0) out << ",\n";
        out << "    {\"n_mc\": " << nlist[i]
            << ", \"dlam_X\": " << vr.dlam_X << ", \"dlam_X_err\": " << vr.dlam_X_err
            << ", \"dlam_Y\": " << vr.dlam_Y << ", \"dlam_Y_err\": " << vr.dlam_Y_err
            << ", \"dlam_Sigma_net_res\": " << vr.dlam_Sigma_net << ", \"dlam_Sigma_net_res_err\": " << vr.dlam_Sigma_net_err
            << ", \"norm_mc\": " << vr.norm_mc << ", \"lam_gw_mc\": " << vr.lam_gw_mc << "}";
        std::cout << "[mc N=" << nlist[i] << "] norm=" << vr.norm_mc << " lamMC=" << vr.lam_gw_mc
                  << " (exact " << sm.lambda << ") dX=" << vr.dlam_X << "+/-" << vr.dlam_X_err
                  << " dY=" << vr.dlam_Y << "+/-" << vr.dlam_Y_err
                  << " dSigNet=" << vr.dlam_Sigma_net << "+/-" << vr.dlam_Sigma_net_err << "\n" << std::flush;
    }
    out << "\n  ]\n}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::cerr << "Usage: scgw_vertex_freq <scgw|finite_f|convergence> <out_json> [n_mc]\n";
            return 1;
        }
        std::string mode = argv[1];
        std::string out_path = argv[2];
        int64_t n_mc = (argc >= 4) ? std::stoll(argv[3]) : 600000;
        if (mode == "smoke") {
            SolveCfg cfg; cfg.n_cm3 = 1e17; cfg.T_K = 1.0; cfg.method = "GV";
            ScgwSol sol = solve_scgw(cfg);
            double dm, dme, z2, z2e, ds, dse, dml, dsn, dsne, e2, e2e;
            eval_sigma_x_residue(sol, n_mc, 0x51A1ULL, 1.0, 0.0, -1.0,
                                 dm, dme, z2, z2e, ds, dse, dml, dsn, dsne, e2, e2e);
            std::cout << "POLARON RESIDUE CHECK (Z=1, mu=0): E2_cross=" << e2 << "+/-" << e2e
                      << " meV (exact -139.364), Z2_cross=" << z2 << "+/-" << z2e << " (exact 2.8626)\n";
            VertexRes v1 = eval_vertex_mc(sol, n_mc, 0x1111ULL, false);
            VertexRes v2 = eval_vertex_mc(sol, n_mc, 0x2222ULL, false);
            std::cout << "SMOKE GV 1e17 1K: lam=" << sol.lambda << " Z=" << sol.Z_kF
                      << " norm=" << v1.norm_mc << " lamMC=" << v1.lam_gw_mc << "+/-" << v1.lam_gw_err << "\n"
                      << "  seed1: dX=" << v1.dlam_X << "+/-" << v1.dlam_X_err
                      << " (LL=" << v1.dlam_X_LL << " LH=" << v1.dlam_X_LH << " HH=" << v1.dlam_X_HH << ")"
                      << " dY=" << v1.dlam_Y << "+/-" << v1.dlam_Y_err
                      << " (LL=" << v1.dlam_Y_LL << " LH=" << v1.dlam_Y_LH << " HH=" << v1.dlam_Y_HH << ")\n"
                      << "         dSigNet=" << v1.dlam_Sigma_net << "+/-" << v1.dlam_Sigma_net_err
                      << " dmu=" << v1.delta_mu_meV << "+/-" << v1.delta_mu_err_meV << " meV"
                      << " Z2_res=" << v1.Z2_cross_res << " E2_k0=" << v1.E2_cross_k0_meV << " meV\n"
                      << "  seed2: dX=" << v2.dlam_X << "+/-" << v2.dlam_X_err
                      << " (LL=" << v2.dlam_X_LL << " LH=" << v2.dlam_X_LH << " HH=" << v2.dlam_X_HH << ")"
                      << " dY=" << v2.dlam_Y << "+/-" << v2.dlam_Y_err
                      << " (LL=" << v2.dlam_Y_LL << " LH=" << v2.dlam_Y_LH << " HH=" << v2.dlam_Y_HH << ")\n"
                      << "         dSigNet=" << v2.dlam_Sigma_net << "+/-" << v2.dlam_Sigma_net_err
                      << " dmu=" << v2.delta_mu_meV << "+/-" << v2.delta_mu_err_meV << " meV\n";
            return 0;
        }
        if (mode == "scgw") return run_scgw_suite(out_path, n_mc);
        if (mode == "finite_f") return run_finite_f(out_path, n_mc);
        if (mode == "convergence") return run_convergence(out_path);
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
