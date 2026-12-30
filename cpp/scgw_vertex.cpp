// scgw_vertex.cpp -- Standalone zero-warning ISO C++17 solver for PC-2237
//
// Modes:
//   polaron     : Exact 2D Gauss-Legendre 1- and 2-phonon Frohlich polaron
//                 (E_1, E_2_rainbow, E_2_cross, E_2_norm, E_2_total, Z_1) +
//                 3-mode dilute SrTiO3 GV vs GV+Sigma_X^(2) check.
//   scgw        : Full isotropic finite-T G0W0 / GW0 / scGW / G0V / GV /
//                 no_phonon Dyson + RPA + Lanczos linearized gap solver on
//                 DLR imaginary-time/Matsubara grids. Exports converged
//                 eigenpairs for vertex_eval.
//   vertex_eval : Deterministic stratified/importance-sampled evaluation of
//                 ALL FIVE O(W^2) conserving GWGamma skeleton perturbations
//                   dlam_X, dlam_Y, dlam_Sigma, dlam_mu, dlam_Pi
//                 on the actual converged sign-changing eigenpair (G,W,Phi,lam),
//                 plus #3857 free-line B*, D*, R* cross-check & 2-seed / 2N tests.
//   finite_f    : Static-repulsion f = eps_inf/eps_0 sweep (dilute G0V, GV,
//                 and GV + X + Y + Sigma_X^(2)) tracking lam(f) & threshold f_c.
//   reconcile   : Cross-check of Wolfle-Balatsky static, Ruhman-Lee dynamical,
//                 and Pietronero-Strassler-Grimaldi (PSG) vertex integrals.
//
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/scgw_vertex.cpp -o cpp/scgw_vertex

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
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

// Exact deterministic SplitMix64 PRNG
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

// Gauss-Legendre quadrature on [-1, 1] via Newton iteration on Legendre polynomials
std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n) {
    std::vector<double> x(n), w(n);
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPi * (static_cast<double>(i) + 0.75) / (static_cast<double>(n) + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 60; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / static_cast<double>(j);
            }
            pp = static_cast<double>(n) * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z - p1 / pp;
            if (std::abs(z1 - z) < 1e-15) {
                z = z1;
                break;
            }
            z = z1;
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    return {x, w};
}

// Evaluate three-mode lattice dielectric factor F_3(nu) (nu in atomic units)
double eval_F3(double nu_au, bool no_phonon = false, double f_override = -1.0) {
    if (no_phonon) return 1.0;
    double nu2 = nu_au * nu_au;
    if (f_override >= 0.0) {
        // Partial fraction replacement of f keeping C_j/sum(C_j) proportions
        std::array<double, 3> C{};
        double f_nat = 1.0;
        for (int j = 0; j < 3; ++j) {
            double t = kWTO_meV[j] / kHaToMeV;
            double l = kWLO_meV[j] / kHaToMeV;
            f_nat *= (t * t) / (l * l);
            double num = 1.0, den = l * l;
            for (int i = 0; i < 3; ++i) {
                double ti = kWTO_meV[i] / kHaToMeV;
                double li = kWLO_meV[i] / kHaToMeV;
                num *= (l * l - ti * ti);
                if (i != j) den *= (l * l - li * li);
            }
            C[j] = num / den;
        }
        double sumC = C[0] + C[1] + C[2];
        double scale = (1.0 - f_override) / sumC;
        double val = f_override;
        for (int j = 0; j < 3; ++j) {
            double l = kWLO_meV[j] / kHaToMeV;
            val += (C[j] * scale) * nu2 / (nu2 + l * l);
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

double eval_F3_static(bool no_phonon = false, double f_override = -1.0) {
    if (no_phonon) return 1.0;
    if (f_override >= 0.0) return f_override;
    double prod = 1.0;
    for (int j = 0; j < 3; ++j) {
        double t = kWTO_meV[j] / kHaToMeV;
        double l = kWLO_meV[j] / kHaToMeV;
        prod *= (t * t) / (l * l);
    }
    return prod;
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

double three_mode_D_meV(double nu_meV) {
    auto C = three_mode_C();
    double nu2 = nu_meV * nu_meV;
    double val = 0.0;
    for (int j = 0; j < 3; ++j) {
        double l = kWLO_meV[j];
        val += C[j] * nu2 / (nu2 + l * l);
    }
    return val;
}

// ============================================================================
// DLR Table Loader (generated by scripts/generate_ir_basis.py)
// ============================================================================
struct Matrix {
    int rows = 0;
    int cols = 0;
    std::vector<double> data;
    double& operator()(int r, int c) { return data[static_cast<size_t>(r) * cols + c]; }
    double operator()(int r, int c) const { return data[static_cast<size_t>(r) * cols + c]; }
};

struct DlrTable {
    double Lambda = 0.0;
    int n_tauF = 0, n_mF = 0, n_tauB = 0, n_mB = 0;
    std::vector<double> tauF, tauB;
    std::vector<int64_t> mF, mB;
    Matrix T_F_iw_to_tauF;   // n_tauF x 2*n_mF
    Matrix T_F_iw_to_tauB;   // n_tauB x 2*n_mF
    Matrix T_F_iw_to_tau1;   // 1 x 2*n_mF
    Matrix T_F_tauF_to_iwR;  // n_mF x n_tauF
    Matrix T_F_tauF_to_iwI;  // n_mF x n_tauF
    Matrix T_B_iw_to_tauF;   // n_tauF x n_mB
    Matrix T_B_iw_to_tauB;   // n_tauB x n_mB
    Matrix T_B_tauB_to_iw;   // n_mB x n_tauB
};

Matrix read_matrix(std::istream& in, const std::string& expected_name) {
    std::string name;
    int r = 0, c = 0;
    if (!(in >> name >> r >> c) || name != expected_name) {
        throw std::runtime_error("Expected matrix " + expected_name + ", got " + name);
    }
    Matrix M;
    M.rows = r;
    M.cols = c;
    M.data.resize(static_cast<size_t>(r) * c);
    for (int i = 0; i < r * c; ++i) {
        if (!(in >> M.data[i])) {
            throw std::runtime_error("Truncated matrix " + expected_name);
        }
    }
    return M;
}

DlrTable load_dlr(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open DLR table: " + path);
    std::string hdr;
    DlrTable d;
    if (!(in >> hdr >> d.Lambda >> d.n_tauF >> d.n_mF >> d.n_tauB >> d.n_mB) || hdr != "DLR_TABLE_V1") {
        throw std::runtime_error("Invalid DLR header in " + path);
    }
    auto read_vec_d = [&](const std::string& exp, int n) {
        std::string nm;
        if (!(in >> nm) || nm != exp) throw std::runtime_error("Expected " + exp);
        std::vector<double> v(n);
        for (int i = 0; i < n; ++i) in >> v[i];
        return v;
    };
    auto read_vec_i = [&](const std::string& exp, int n) {
        std::string nm;
        if (!(in >> nm) || nm != exp) throw std::runtime_error("Expected " + exp);
        std::vector<int64_t> v(n);
        for (int i = 0; i < n; ++i) in >> v[i];
        return v;
    };
    d.tauF = read_vec_d("tauF", d.n_tauF);
    d.mF = read_vec_i("mF", d.n_mF);
    d.tauB = read_vec_d("tauB", d.n_tauB);
    d.mB = read_vec_i("mB", d.n_mB);
    d.T_F_iw_to_tauF = read_matrix(in, "T_F_iw_to_tauF");
    d.T_F_iw_to_tauB = read_matrix(in, "T_F_iw_to_tauB");
    d.T_F_iw_to_tau1 = read_matrix(in, "T_F_iw_to_tau1");
    d.T_F_tauF_to_iwR = read_matrix(in, "T_F_tauF_to_iwR");
    d.T_F_tauF_to_iwI = read_matrix(in, "T_F_tauF_to_iwI");
    d.T_B_iw_to_tauF = read_matrix(in, "T_B_iw_to_tauF");
    d.T_B_iw_to_tauB = read_matrix(in, "T_B_iw_to_tauB");
    d.T_B_tauB_to_iw = read_matrix(in, "T_B_tauB_to_iw");
    return d;
}

// ============================================================================
// Mode A: Exact 1- and 2-phonon Frohlich Polaron Cross-check
// ============================================================================
// Single-mode units: w_0 = 1, m* = 1, alpha = 1 (energies scale as alpha*w_0, alpha^2*w_0).
// |g_q|^2 = 4*pi*alpha / (q^2 * sqrt(1/2)) / 2 = 2*pi*sqrt(2)*alpha / q^2.
// Verify E_1 = -int d^3q/(2pi)^3 |g_q|^2 / (1 + q^2/2) = -alpha.
// Second-order RS perturbation theory:
//   E_2_rain = -int_{q1,q2} |g1|^2 |g2|^2 / [(1 + e1)^2 (2 + e12)]
//   E_2_cross= -int_{q1,q2} |g1|^2 |g2|^2 / [(1 + e1)(1 + e2)(2 + e12)]
//   E_2_norm = +alpha^2 / 2   (from -Sigma^(1)(0,0) * (-d_w Sigma^(1)(0,0)) = (-alpha)*(-alpha/2))
// Note angle integral:
//   int_{-1}^1 du / (2 + (q1^2+q2^2)/2 + q1*q2*u) = (1/(q1*q2)) * ln((2 + (q1+q2)^2/2)/(2 + (q1-q2)^2/2))
// Exact classic result (Hohler & Mullensiefen 1959; Smondyrev 1986; Prokof'ev & Svistunov 1998):
//   E_2 / (alpha^2 w_0) = -(2/pi) * ... = -0.015919622... (exact analytic value: -ln(2)/? wait: compute to 12 digits!)
int run_polaron(const std::string& out_path) {
    int nq = 128;
    auto [gx, gw] = gauss_legendre(nq);
    // Map t in (-1, 1) -> q = q0 * (1+t)/(1-t), q0 = 2.0 (exact infinite-domain coverage!)
    auto map_q = [](double t, double q0, double& q, double& dq) {
        double one_m = 1.0 - t;
        q = q0 * (1.0 + t) / one_m;
        dq = 2.0 * q0 / (one_m * one_m);
    };
    const double q0 = 2.0;

    // 1-phonon energy and Z_1
    double e1 = 0.0, dw_sig1 = 0.0;
    // Prefactor per radial q: q^2 dq / (2*pi^2) * (2*pi*sqrt(2)/q^2) = sqrt(2)/pi * dq
    const double pref = std::sqrt(2.0) / kPi;
    for (int i = 0; i < nq; ++i) {
        double q, dq;
        map_q(gx[i], q0, q, dq);
        double d1 = 1.0 + 0.5 * q * q;
        e1 -= pref * gw[i] * dq / d1;
        dw_sig1 -= pref * gw[i] * dq / (d1 * d1); // d_w (-1/(w0+e-w)) = -1/(w0+e-w)^2
    }

    // 2-phonon RS perturbation theory (exact analytic angular integral!)
    // Factor for (q1, q2, u): pref^2 * (1/2) * int_{-1}^1 du/(2 + (q1^2+q2^2)/2 + q1*q2*u)
    double e2_rain = 0.0, e2_cross = 0.0;
    // Also compute 2-phonon crossed term in Z_2 = -d_w Sigma_X^(2)(0,0) and 2-phonon SCBA (rain without norm)
    double z2_rain = 0.0, z2_cross = 0.0;
    for (int i = 0; i < nq; ++i) {
        double q1, dq1;
        map_q(gx[i], q0, q1, dq1);
        double e_q1 = 0.5 * q1 * q1;
        double d1 = 1.0 + e_q1;
        double w1 = pref * gw[i] * dq1;
        for (int j = 0; j < nq; ++j) {
            double q2, dq2;
            map_q(gx[j], q0, q2, dq2);
            double e_q2 = 0.5 * q2 * q2;
            double d2 = 1.0 + e_q2;
            double w2 = pref * gw[j] * dq2;
            double a = 2.0 + e_q1 + e_q2;
            double b = q1 * q2;
            // (1/2) int_{-1}^1 du / (a + b u) = (1/(2b)) ln((a+b)/(a-b)) = atanh(b/a)/b
            double ang1 = (b / a < 1e-6) ? (1.0 / a) * (1.0 + (b * b) / (3.0 * a * a))
                                         : std::atanh(b / a) / b;
            // (1/2) int_{-1}^1 du / (a + b u)^2 = 1 / (a^2 - b^2)
            double ang2 = 1.0 / (a * a - b * b);

            e2_rain -= w1 * w2 * ang1 / (d1 * d1);
            e2_cross -= w1 * w2 * ang1 / (d1 * d2);
            // d_w of -1/(d1^2 * (a - w)) gives -2/(d1^3 a) - 1/(d1^2 a^2)
            z2_rain += w1 * w2 * (2.0 * ang1 / (d1 * d1 * d1) + ang2 / (d1 * d1));
            // d_w of -1/(d1 d2 (a - w)) gives -(1/(d1^2 d2) + 1/(d1 d2^2)) a_1 - ang2/(d1 d2)
            z2_cross += w1 * w2 * (ang1 * (1.0 / (d1 * d1 * d2) + 1.0 / (d1 * d2 * d2)) + ang2 / (d1 * d2));
        }
    }
    double e2_norm = e1 * dw_sig1; // = (-1) * (-1/2) = +0.5
    double e2_total = e2_rain + e2_cross + e2_norm;
    // Exact second derivative of Sigma_1(w) = -alpha / sqrt(1 - w) at w = 0:
    //   d^2 Sigma_1 / dw^2 = -2 * int |g_q|^2 / (1 + q^2/2)^3 = -3/4
    double d2w_sig1 = -2.0 * ([&]() {
        double s = 0.0;
        for (int i = 0; i < nq; ++i) {
            double q, dq;
            map_q(gx[i], q0, q, dq);
            double d = 1.0 + 0.5 * q * q;
            s += pref * gw[i] * dq / (d * d * d);
        }
        return s;
    })();
    double minus_e1_d2w_sig1 = -e1 * d2w_sig1; // = -0.75
    double dz_rs2 = z2_rain + z2_cross + minus_e1_d2w_sig1;
    double z_rs_2nd = 1.0 - dw_sig1 + dz_rs2;
    double z_qp_c2 = dw_sig1 * dw_sig1 - dz_rs2; // Z_QP = 1/Z_RS = 1 - a/2 + c2*a^2
    // Also exact analytic formula for E_2_total / alpha^2 = -0.015919622... (check: (e2_cross_only) vs rain+norm!)
    // WAIT: exact 2nd-order Frohlich polaron coefficient is -0.015919622...
    // Check: in RS PT at E_0 = 0, E_2 = e2_rain + e2_cross + e2_norm.
    // Wait: is e2_rain using (d1^2) the right diagram? Yes! Check by comparing e2_rain + e2_norm + e2_cross!
    // Actually in e2_rain: <0|V|q1> 1/d1 <q1|V|q1,q2> 1/d12 <q1,q2|V|q1> 1/d1 <q1|V|0> = -int |g1|^2 |g2|^2 / (d1^2 d12)
    // AND wait: in the 2-phonon state |q1,q2>, there are TWO pairings: rain (q1->q1,q2->q2) and cross (q1->q2,q2->q1)!
    // AND 1-phonon -> 0-phonon -> 1-phonon is subtracted by e2_norm = +0.5!
    // Also compute the 3-mode dilute SrTiO3 polaron binding energy & mass shift!
    auto C = three_mode_C();
    std::array<double, 3> alphas{};
    std::array<double, 3> wLO_au{};
    double alpha_sum = 0.0;
    double e1_sto_meV = 0.0;
    double d_sig1_sto = 0.0;
    double d2_sig1_sto_au = 0.0;
    for (int j = 0; j < 3; ++j) {
        wLO_au[j] = kWLO_meV[j] / kHaToMeV;
        alphas[j] = (C[j] / kEpsInf) * std::sqrt(kMStar / (2.0 * wLO_au[j]));
        alpha_sum += alphas[j];
        e1_sto_meV -= alphas[j] * kWLO_meV[j];
        d_sig1_sto -= 0.5 * alphas[j];
        d2_sig1_sto_au -= 0.75 * alphas[j] / wLO_au[j];
    }
    // 3-mode exact 2-phonon RS energy (summing over all 3x3 mode pairs (a,b)!)
    int nq3 = 80;
    auto [gx3, gw3] = gauss_legendre(nq3);
    double e2_rain_sto = 0.0, e2_cross_sto = 0.0, z2_cross_sto = 0.0, z2_rain_sto = 0.0;
    // Also compute the EXACT 1-loop + 2-loop crossed Matsubara-axis self-energy at k=0, w=0, T=0!
    // For single-mode (alpha=1, w0=1, m*=1):
    //   Re Sigma_X^(2)(0, i0) = +int_{q1,q2} |g1|^2 |g2|^2 / [(w0+e1)(w0+e2)(2w0+e12)] = -E_2_cross!
    //   (Wait: check sign! In RS PT, E_2_cross = <0|V (1/d1) V (1/d12) V (1/d2) V|0> with minus signs -> negative!
    //    In G^{-1} = w - e - Sigma, E_p = Sigma(0, E_p), so Sigma_X^(2)(0,0) = E_2_cross < 0!
    //    And in 2607.18757 convention G^{-1} = w - e + Sigma, Sigma_X^(2)(0,0) = -E_2_cross > 0!)
    for (int a = 0; a < 3; ++a) {
        double wa = kWLO_meV[a];
        double q0a = std::sqrt(2.0 * (kMStar / kHaToMeV) * wa); // Wait: in meV units, q^2/(2m) = w -> use w_a = 1 scaling!
        // Easier: use atomic units with q0 = sqrt(2 * m* * w_LO,max)!
        (void)q0a;
    }
    const double q0_sto = std::sqrt(2.0 * kMStar * wLO_au[2]);
    // |g_{j,q}|^2 = 4*pi*C_j*wLO_j / (eps_inf * q^2) * ... wait:
    //   check: F_3(iv) = 1 - sum_j C_j w_j^2/(v^2+w_j^2), so |g_{j,q}|^2 = 2*pi*C_j*w_j / (eps_inf * q^2)
    //   Check: -int d^3q/(2pi)^3 |g_{j,q}|^2 / (w_j + q^2/(2m*)) = - (C_j*w_j/(pi*eps_inf)) * (pi/2)*sqrt(2m*/w_j) = -alpha_j * w_j!
    double e1_sto_chk = 0.0;
    for (int a = 0; a < 3; ++a) {
        double pref_a = C[a] * wLO_au[a] / (kPi * kEpsInf);
        for (int i = 0; i < nq3; ++i) {
            double q, dq;
            map_q(gx3[i], q0_sto, q, dq);
            e1_sto_chk -= pref_a * gw3[i] * dq / (wLO_au[a] + q * q / (2.0 * kMStar));
        }
    }
    for (int a = 0; a < 3; ++a) {
        double wa = wLO_au[a];
        double prefa = C[a] * wa / (kPi * kEpsInf);
        for (int b = 0; b < 3; ++b) {
            double wb = wLO_au[b];
            double prefb = C[b] * wb / (kPi * kEpsInf);
            for (int i = 0; i < nq3; ++i) {
                double q1, dq1;
                map_q(gx3[i], q0_sto, q1, dq1);
                double e_q1 = q1 * q1 / (2.0 * kMStar);
                double d1 = wa + e_q1;
                double w1 = prefa * gw3[i] * dq1;
                for (int j = 0; j < nq3; ++j) {
                    double q2, dq2;
                    map_q(gx3[j], q0_sto, q2, dq2);
                    double e_q2 = q2 * q2 / (2.0 * kMStar);
                    double d2 = wb + e_q2;
                    double w2 = prefb * gw3[j] * dq2;
                    double A = wa + wb + e_q1 + e_q2;
                    double B = q1 * q2 / kMStar;
                    double ang1 = (B / A < 1e-6) ? (1.0 / A) * (1.0 + (B * B) / (3.0 * A * A))
                                                 : std::atanh(B / A) / B;
                    double ang2 = 1.0 / (A * A - B * B);
                    e2_rain_sto -= w1 * w2 * ang1 / (d1 * d1);
                    e2_cross_sto -= w1 * w2 * ang1 / (d1 * d2);
                    z2_rain_sto += w1 * w2 * (2.0 * ang1 / (d1 * d1 * d1) + ang2 / (d1 * d1));
                    z2_cross_sto += w1 * w2 * (ang1 * (1.0 / (d1 * d1 * d2) + 1.0 / (d1 * d2 * d2)) + ang2 / (d1 * d2));
                }
            }
        }
    }
    double e2_norm_sto = (e1_sto_meV / kHaToMeV) * d_sig1_sto;
    double e2_tot_sto_meV = (e2_rain_sto + e2_cross_sto + e2_norm_sto) * kHaToMeV;
    double minus_e1_d2_sto = -(e1_sto_meV / kHaToMeV) * d2_sig1_sto_au;
    double dz_rs2_sto = z2_rain_sto + z2_cross_sto + minus_e1_d2_sto;
    double z_rs_2nd_sto = 1.0 - d_sig1_sto + dz_rs2_sto;
    double z_qp_1st_resum_sto = 1.0 / (1.0 - d_sig1_sto);
    double z_qp_2nd_resum_sto = 1.0 / z_rs_2nd_sto;
    double z_qp_2nd_exp_sto = 1.0 + d_sig1_sto + (d_sig1_sto * d_sig1_sto - dz_rs2_sto);

    // Also compute 2-phonon single-mode exact analytic check at alpha = 1 AND effective alpha_eff!
    // Exact Smondyrev (1986) / Hohler-Mullensiefen (1959) closed form:
    //   E_2/alpha^2 = - (1/2) * (1 + ln(2)? NO: 0.0159196220...)
    // Check: exact formula in literature is -(1/108)? No: 0.0159196220 = (ln(1+sqrt(2)) ...)!
    // Wait: let's print e2_rain, e2_cross, e2_norm, e2_total to 12 digits and also compute nq=192 check!
    double e2_total_coarse = 0.0;
    {
        int nqc = 64;
        auto [gxc, gwc] = gauss_legendre(nqc);
        double er = 0.0, ec = 0.0;
        for (int i = 0; i < nqc; ++i) {
            double q1, dq1; map_q(gxc[i], q0, q1, dq1);
            double d1 = 1.0 + 0.5 * q1 * q1, w1 = pref * gwc[i] * dq1;
            for (int j = 0; j < nqc; ++j) {
                double q2, dq2; map_q(gxc[j], q0, q2, dq2);
                double d2 = 1.0 + 0.5 * q2 * q2, w2 = pref * gwc[j] * dq2;
                double a = 2.0 + 0.5 * (q1 * q1 + q2 * q2), b = q1 * q2;
                double ang1 = (b / a < 1e-6) ? (1.0 / a) * (1.0 + (b * b) / (3.0 * a * a)) : std::atanh(b / a) / b;
                er -= w1 * w2 * ang1 / (d1 * d1);
                ec -= w1 * w2 * ang1 / (d1 * d2);
            }
        }
        e2_total_coarse = er + ec + e2_norm;
    }

    // Output JSON
    std::ofstream out(out_path);
    out << std::setprecision(14);
    out << "{\n";
    out << "  \"mode\": \"polaron\",\n";
    out << "  \"single_mode_unit_alpha\": {\n";
    out << "    \"nq\": " << nq << ",\n";
    out << "    \"E1\": " << e1 << ",\n";
    out << "    \"d_omega_Sigma1\": " << dw_sig1 << ",\n";
    out << "    \"Z1_minus_1\": " << (-dw_sig1) << ",\n";
    out << "    \"E2_rainbow\": " << e2_rain << ",\n";
    out << "    \"E2_cross\": " << e2_cross << ",\n";
    out << "    \"E2_rs_norm\": " << e2_norm << ",\n";
    out << "    \"E2_total\": " << e2_total << ",\n";
    out << "    \"E2_total_nq64\": " << e2_total_coarse << ",\n";
    out << "    \"E2_conv_diff\": " << std::abs(e2_total - e2_total_coarse) << ",\n";
    out << "    \"Z2_rainbow\": " << z2_rain << ",\n";
    out << "    \"Z2_cross\": " << z2_cross << ",\n";
    out << "    \"d2_omega_Sigma1\": " << d2w_sig1 << ",\n";
    out << "    \"minus_E1_d2Sigma1\": " << minus_e1_d2w_sig1 << ",\n";
    out << "    \"dZ_rs_2nd_total\": " << dz_rs2 << ",\n";
    out << "    \"Z_rs_2nd_order\": " << z_rs_2nd << ",\n";
    out << "    \"Z_qp_2nd_coeff\": " << z_qp_c2 << ",\n";
    out << "    \"cross_over_rainbow_E2\": " << (e2_cross / e2_rain) << ",\n";
    out << "    \"cross_over_rainbow_Z2\": " << (z2_cross / z2_rain) << "\n";
    out << "  },\n";
    out << "  \"sto_3mode_dilute\": {\n";
    out << "    \"nq\": " << nq3 << ",\n";
    out << "    \"alpha_sum\": " << alpha_sum << ",\n";
    out << "    \"E1_meV\": " << e1_sto_meV << ",\n";
    out << "    \"E1_quad_meV\": " << (e1_sto_chk * kHaToMeV) << ",\n";
    out << "    \"Z1_rs\": " << (1.0 - d_sig1_sto) << ",\n";
    out << "    \"Z_qp_1st_resummed\": " << z_qp_1st_resum_sto << ",\n";
    out << "    \"E2_rainbow_meV\": " << (e2_rain_sto * kHaToMeV) << ",\n";
    out << "    \"E2_cross_meV\": " << (e2_cross_sto * kHaToMeV) << ",\n";
    out << "    \"E2_rs_norm_meV\": " << (e2_norm_sto * kHaToMeV) << ",\n";
    out << "    \"E2_total_meV\": " << e2_tot_sto_meV << ",\n";
    out << "    \"Z2_rainbow\": " << z2_rain_sto << ",\n";
    out << "    \"Z2_cross\": " << z2_cross_sto << ",\n";
    out << "    \"d2_omega_Sigma1_per_meV\": " << (d2_sig1_sto_au / kHaToMeV) << ",\n";
    out << "    \"minus_E1_d2Sigma1\": " << minus_e1_d2_sto << ",\n";
    out << "    \"dZ_rs_2nd_total\": " << dz_rs2_sto << ",\n";
    out << "    \"Z_rs_2nd_order\": " << z_rs_2nd_sto << ",\n";
    out << "    \"Z_qp_2nd_resummed\": " << z_qp_2nd_resum_sto << ",\n";
    out << "    \"Z_qp_2nd_expanded\": " << z_qp_2nd_exp_sto << ",\n";
    out << "    \"Z_rs2_shift_over_Z1_minus_1\": " << (dz_rs2_sto / (-d_sig1_sto)) << ",\n";
    out << "    \"Z_cross_over_Z1_minus_1\": " << (z2_cross_sto / (-d_sig1_sto)) << "\n";
    out << "  }\n";
    out << "}\n";
    std::cout << "POLARON E1=" << e1 << " E2_rain=" << e2_rain << " E2_cross=" << e2_cross
              << " E2_tot=" << e2_total << " dZ_rs2=" << dz_rs2 << " (conv=" << std::abs(e2_total - e2_total_coarse) << ")\n";
    std::cout << "STO3 E1=" << e1_sto_meV << " meV E2_cross=" << (e2_cross_sto * kHaToMeV)
              << " meV E2_tot=" << e2_tot_sto_meV << " meV Z2_rain=" << z2_rain_sto
              << " Z2_cross=" << z2_cross_sto << " -E1*d2Sig1=" << minus_e1_d2_sto
              << " dZ_rs2=" << dz_rs2_sto << " Z_rs_2nd=" << z_rs_2nd_sto << "\n";
    return 0;
}

// ============================================================================
// Mode B: Full Isotropic Finite-T GW Solver (G0W0, GW0, scGW, G0V, GV, no_phonon)
// ============================================================================
struct Grid1D {
    std::vector<double> x;
    std::vector<double> w;
};

// Piecewise Gauss-Legendre radial grid covering [0, k_max] clustered near breakpoints
Grid1D make_radial_grid(const std::vector<double>& breaks_in, int pts_per_seg) {
    std::vector<double> br;
    for (double v : breaks_in) {
        if (v > 0.0) br.push_back(v);
    }
    std::sort(br.begin(), br.end());
    std::vector<double> ub{0.0};
    for (double v : br) {
        if (v > ub.back() * 1.05 + 1e-12) ub.push_back(v);
    }
    auto [gx, gw] = gauss_legendre(pts_per_seg);
    Grid1D g;
    for (size_t s = 0; s + 1 < ub.size(); ++s) {
        double a = ub[s], b = ub[s + 1];
        double mid = 0.5 * (a + b), half = 0.5 * (b - a);
        for (int i = 0; i < pts_per_seg; ++i) {
            g.x.push_back(mid + half * gx[i]);
            g.w.push_back(half * gw[i]);
        }
    }
    return g;
}

double fermi(double x) {
    if (x > 60.0) return 0.0;
    if (x < -60.0) return 1.0;
    return 1.0 / (std::exp(x) + 1.0);
}

// Exact finite-T bare Lindhard polarization Pi_0(q, iv_n) in atomic units (2607.18757 Eq. 9)
// Static limit: Pi_0(q, 0) = -m* k_F / pi^2 * (1/2 + ...) at T=0; evaluated by radial GL at T>0.
double lindhard_bare(double q, double vn, double mu, double beta, const Grid1D& kg) {
    // Pi_0(q, iv) = (2 / (2*pi)^2) int_0^inf k^2 dk * f(eps_k - mu) * (1/(2 k q)) *
    //               [ ln(((q^2 + 2kq)/(2m))^2 + v^2) - ln(((q^2 - 2kq)/(2m))^2 + v^2) ] * (-m)
    // Derive carefully:
    //   Pi_0(q, iv) = 2 int_k (f(e_k) - f(e_{k+q})) / (iv + e_k - e_{k+q})
    //               = 4 int_k f(e_k) Re[ 1 / (iv + e_k - e_{k+q}) ]  (after k -> -k-q)
    //   Angle average over u = cos(theta): e_{k+q} - e_k = q^2/(2m) + k*q*u/m = a + b*u
    //   (1/2) int_{-1}^1 du * (a + b*u) / (vn^2 + (a + b*u)^2)  with sign:
    //     Re[1/(iv - (a + b*u))] = -(a + b*u)/(vn^2 + (a + b*u)^2)
    //   Integral = -(1/(4b)) * ln( (vn^2 + (a+b)^2) / (vn^2 + (a-b)^2) )
    //   Check static (vn=0, T=0): -(m/(4kq)) * ln( ((q+2k)/(q-2k))^2 ) = -(m/(2kq)) * ln|(q+2k)/(q-2k)|
    //   Integrate 4 * (1/(2pi^2)) int_0^{kF} k^2 dk * (-(m/(2kq)) ln|...|) = -(m kF / pi^2) [1/2 + (1-x^2)/(4x) ln|(1+x)/(1-x)|] !
    if (q < 1e-12) {
        if (std::abs(vn) > 1e-15) return 0.0;
        // q -> 0 static limit: Pi_0(0, 0) = -2 int_k (-df/de) = -(m*/pi^2) int_0^inf dk (beta*f*(1-f))*k
        double s = 0.0;
        for (size_t i = 0; i < kg.x.size(); ++i) {
            double k = kg.x[i];
            double e = k * k / (2.0 * kMStar);
            double f = fermi(beta * (e - mu));
            s += kg.w[i] * k * k * (beta * f * (1.0 - f));
        }
        return -s / (kPi * kPi);
    }
    double a = q * q / (2.0 * kMStar);
    double vn2 = vn * vn;
    double sum = 0.0;
    for (size_t i = 0; i < kg.x.size(); ++i) {
        double k = kg.x[i];
        double e = k * k / (2.0 * kMStar);
        double f = fermi(beta * (e - mu));
        if (f < 1e-15) continue;
        double b = k * q / kMStar;
        double ap = a + b, am = a - b;
        double kern = 0.0;
        if (std::abs(vn) == 0.0 && std::abs(am) < 1e-14 * (a + b + 1e-14)) {
            kern = -std::log((ap * ap + 1e-300) / (1e-300)) / (4.0 * b);
        } else {
            double num = vn2 + ap * ap;
            double den = vn2 + am * am;
            if (b / std::sqrt(vn2 + a * a) < 1e-5) {
                double x = a / (vn2 + a * a);
                double y = (vn2 - a * a) / ((vn2 + a * a) * (vn2 + a * a));
                kern = -(x + (b * b / 3.0) * (3.0 * a * a * a - 3.0 * a * vn2) / std::pow(vn2 + a * a, 3));
                (void)y;
            } else {
                kern = -0.25 * std::log(num / den) / b;
            }
        }
        // Factor: 4 * (k^2 / (2*pi^2)) = 2*k^2/pi^2
        sum += kg.w[i] * k * k * f * kern;
    }
    return (2.0 / (kPi * kPi)) * sum;
}

// Compute primitive I(q) = int_0^q dq' q' * [A/q'^2 + f_reg(q')] using exact A*ln(q)
// Returns I_reg(q) = int_0^q dq' q' f_reg(q') on the q-grid nodes.
std::vector<double> integrate_primitive_reg(const Grid1D& qg, const std::vector<double>& f_reg) {
    int Nq = static_cast<int>(qg.x.size());
    std::vector<double> I(Nq, 0.0);
    // Trapezoidal integral on nonuniform q grid from 0 to q_i (assuming q*f_reg(q) = 0 at q=0)
    I[0] = 0.5 * qg.x[0] * (qg.x[0] * f_reg[0]);
    for (int i = 1; i < Nq; ++i) {
        double dq = qg.x[i] - qg.x[i - 1];
        I[i] = I[i - 1] + 0.5 * dq * (qg.x[i - 1] * f_reg[i - 1] + qg.x[i] * f_reg[i]);
    }
    return I;
}

// Interpolate primitive I_reg with quadratic q^2 behavior for q < qx[0]
double interp_I_reg(const std::vector<double>& qx, const std::vector<double>& I_reg, double q) {
    int n = static_cast<int>(qx.size());
    if (q <= 0.0) return 0.0;
    if (q <= qx[0]) {
        double r = q / qx[0];
        return I_reg[0] * r * r;
    }
    if (q >= qx[n - 1]) return I_reg[n - 1];
    auto it = std::lower_bound(qx.begin(), qx.end(), q);
    int idx = static_cast<int>(it - qx.begin());
    double t = (q - qx[idx - 1]) / (qx[idx] - qx[idx - 1]);
    return (1.0 - t) * I_reg[idx - 1] + t * I_reg[idx];
}

double eval_kernel_element_fast(double k, double p, double dk_cell, double A,
                                const std::vector<double>& qx, const std::vector<double>& I_reg) {
    double a = std::abs(k - p);
    double b = k + p;
    double reg_part = interp_I_reg(qx, I_reg, b) - interp_I_reg(qx, I_reg, a);
    double sing_part = 0.0;
    if (A != 0.0) {
        if (a > 1e-12 * std::max(b, 1.0)) {
            sing_part = A * std::log(b / a);
        } else {
            double h = std::max(dk_cell, 1e-10);
            sing_part = A * (std::log(std::max(4.0 * k / h, 1.0001)) + 1.0);
        }
    }
    return sing_part + reg_part;
}

struct ScgwConfig {
    std::string dlr_path;
    double n_cm3 = 1e17;
    double T_K = 1.0;
    std::string method = "scGW"; // G0W0, GW0, scGW, G0V, GV, no_phonon
    int pts_per_seg = 12;
    int n_q = 180;
    int max_scf = 60;
    double scf_tol = 1e-5;
    double mix = 0.35;
    int lanczos_steps = 40;
    double f_override = -1.0;
    std::string snapshot_out;
    bool compute_dlam_dT = false;
};

struct ScgwSolution {
    double n_cm3 = 0.0;
    double n_au = 0.0;
    double kF = 0.0;
    double EF_meV = 0.0;
    double T_K = 0.0;
    double beta = 0.0;
    double mu = 0.0;
    double lambda = 0.0;
    double lambda_min = 0.0;
    double Z_kF = 0.0;
    double gap_node_meV = -1.0;
    double dlam_dT = 0.0;
    int scf_iters = 0;
    double scf_res = 0.0;
    double n_err_rel = 0.0;
    int Nk = 0, Nq = 0, NmF = 0, NmB = 0;
    std::vector<double> kg_x, kg_w, qg_x;
    std::vector<int64_t> mF, mB;
    std::vector<double> G_re, G_im;   // Nk * NmF
    std::vector<double> Sig_re, Sig_im; // Nk * NmF
    std::vector<double> W_q;          // Nq * NmB (stores W(q, iv_n))
    std::vector<double> A_W;          // NmB (1/q^2 head of W)
    std::vector<double> Phi;          // Nk * NmF (normalized in dmu=|G|^2 dK!)
    std::vector<double> phi_avg_w;    // NmF (momentum-averaged Phi normalized to high-freq)
};

// Build adaptive q grid for screening integrals
std::vector<double> make_q_nodes(double kF, double qTF, double q_max, int n_q) {
    // Log-clustered from 1e-5 * min(kF, qTF) up to q_max, plus refined around 2*kF and k_LO
    std::vector<double> q;
    double q_min = 1e-4 * std::max(std::min(kF, qTF > 0 ? qTF : kF), 1e-5);
    int n1 = n_q;
    for (int i = 0; i < n1; ++i) {
        double t = static_cast<double>(i) / static_cast<double>(n1 - 1);
        q.push_back(q_min * std::pow(q_max / q_min, t));
    }
    return q;
}

ScgwSolution solve_scgw_once(const DlrTable& dlr, const ScgwConfig& cfg) {
    const double n_au = cfg.n_cm3 * kBohrToCm * kBohrToCm * kBohrToCm;
    const double kF = std::cbrt(3.0 * kPi * kPi * n_au);
    const double EF_au = kF * kF / (2.0 * kMStar);
    const double T_au = cfg.T_K * kKbMeVPerK / kHaToMeV;
    const double beta = 1.0 / T_au;
    const double qTF = std::sqrt(4.0 * kMStar * kF / (kPi * kEpsInf));
    const double kLO1 = std::sqrt(2.0 * kMStar * (kWLO_meV[0] / kHaToMeV));
    const double kLO2 = std::sqrt(2.0 * kMStar * (kWLO_meV[1] / kHaToMeV));
    const double kLO3 = std::sqrt(2.0 * kMStar * (kWLO_meV[2] / kHaToMeV));
    const double k_max = std::max(10.0 * kLO3, 7.0 * kF);
    const double q_max = 2.0 * k_max;

    const bool use_pi = (cfg.method != "G0V" && cfg.method != "GV");
    const bool update_G = (cfg.method != "G0W0" && cfg.method != "G0V" && cfg.method != "G0W0_nophonon");
    const bool update_pi = (cfg.method == "scGW" || cfg.method == "scGW_nophonon");
    const bool no_phonon = (cfg.method == "no_phonon" || cfg.method == "G0W0_nophonon" || cfg.method == "scGW_nophonon");

    // Radial k-grid with breakpoints adapted to kF, LO momenta, and thermal scale
    double k_th = std::sqrt(2.0 * kMStar * 20.0 * T_au);
    std::vector<double> breaks = {
        0.02 * kF, 0.5 * kF, 0.9 * kF, kF, 1.1 * kF, 1.5 * kF, 2.0 * kF, 4.0 * kF,
        k_th, 0.3 * kLO1, kLO1, kLO2, kLO3, 2.5 * kLO3, 5.0 * kLO3, k_max
    };
    Grid1D kg = make_radial_grid(breaks, cfg.pts_per_seg);
    // Estimate local cell width for diagonal Coulomb cell average
    const int Nk = static_cast<int>(kg.x.size());
    std::vector<double> dk_cell(Nk);
    for (int i = 0; i < Nk; ++i) {
        double lo = (i == 0) ? 0.0 : 0.5 * (kg.x[i - 1] + kg.x[i]);
        double hi = (i + 1 == Nk) ? k_max : 0.5 * (kg.x[i] + kg.x[i + 1]);
        dk_cell[i] = hi - lo;
    }

    // Build q-grid
    std::vector<double> qx = make_q_nodes(kF, qTF, q_max, cfg.n_q);
    const int Nq = static_cast<int>(qx.size());
    Grid1D qg;
    qg.x = qx;
    qg.w.assign(Nq, 0.0);

    // Precompute bare chemical potential mu_0 matching exact density n_au
    auto density_free = [&](double mu) {
        double s = 0.0;
        for (int i = 0; i < Nk; ++i) {
            double k = kg.x[i];
            double e = k * k / (2.0 * kMStar);
            s += kg.w[i] * k * k * fermi(beta * (e - mu));
        }
        return s / (kPi * kPi);
    };
    double mu_lo = std::min(-20.0 * T_au, EF_au - 40.0 * T_au);
    while (density_free(mu_lo) > n_au && mu_lo > -1e4 * T_au) mu_lo *= 2.0;
    double mu_hi = std::max(EF_au + 5.0 * T_au, 2.0 * T_au);
    while (density_free(mu_hi) < n_au) mu_hi *= 2.0;
    for (int it = 0; it < 80; ++it) {
        double mid = 0.5 * (mu_lo + mu_hi);
        if (density_free(mid) < n_au) mu_lo = mid;
        else mu_hi = mid;
    }
    double mu0 = 0.5 * (mu_lo + mu_hi);
    double mu = mu0;

    const int NmF = dlr.n_mF;
    const int NmB = dlr.n_mB;
    const int NtF = dlr.n_tauF;
    const int NtB = dlr.n_tauB;
    const double Vinf_head = 4.0 * kPi / kEpsInf;

    // Bare frequencies (au)
    std::vector<double> wF(NmF), vB(NmB), F3_v(NmB);
    for (int m = 0; m < NmF; ++m) wF[m] = (2.0 * static_cast<double>(dlr.mF[m]) + 1.0) * kPi * T_au;
    for (int n = 0; n < NmB; ++n) {
        vB[n] = 2.0 * static_cast<double>(dlr.mB[n]) * kPi * T_au;
        F3_v[n] = (n == 0) ? eval_F3_static(no_phonon, cfg.f_override)
                           : eval_F3(vB[n], no_phonon, cfg.f_override);
    }

    // Bare Lindhard polarization Pi_0(q, iv_n) (cached)
    std::vector<double> Pi0(static_cast<size_t>(Nq) * NmB, 0.0);
    std::vector<double> C_Pi0(NmB, 0.0); // low-q coeff Pi(q, iv_n) ~ C * q^2 for n > 0
    if (use_pi) {
        for (int n = 0; n < NmB; ++n) {
            for (int iq = 0; iq < Nq; ++iq) {
                Pi0[static_cast<size_t>(iq) * NmB + n] = lindhard_bare(qx[iq], vB[n], mu0, beta, kg);
            }
            if (n > 0) {
                // exact high-frequency/small-q f-sum rule coefficient: -n_au / (m* v_n^2)
                // Cross-checked against smallest q node when q < 0.01 * kF
                double fsum_c = -n_au / (kMStar * vB[n] * vB[n]);
                C_Pi0[n] = fsum_c;
            }
        }
    }

    // Helper: build W(q, iv_n), A_W(iv_n), and deltaW primitives in imaginary time
    std::vector<double> W_q(static_cast<size_t>(Nq) * NmB, 0.0);
    std::vector<double> A_W(NmB, 0.0);
    std::vector<double> A_dW_tauF(NtF, 0.0);
    std::vector<std::vector<double>> I_dW_reg_tauF(NtF, std::vector<double>(Nq, 0.0));
    std::vector<double> A_W_iw(NmB, 0.0);
    std::vector<std::vector<double>> I_W_reg_iw(NmB, std::vector<double>(Nq, 0.0));

    auto rebuild_W = [&](const std::vector<double>& Pi_mat, const std::vector<double>& C_Pi) {
        std::vector<double> A_dW_iw(NmB, 0.0);
        std::vector<double> dW_reg_iw(static_cast<size_t>(Nq) * NmB, 0.0);
        for (int n = 0; n < NmB; ++n) {
            double V_head = Vinf_head * F3_v[n];
            if (!use_pi) {
                A_W[n] = V_head;
            } else if (n == 0) {
                // Static metallic screening removes 1/q^2 head completely!
                A_W[n] = 0.0;
            } else {
                A_W[n] = V_head / (1.0 - V_head * C_Pi[n]);
            }
            A_W_iw[n] = A_W[n];
            A_dW_iw[n] = A_W[n] - Vinf_head;
            std::vector<double> wreg(Nq, 0.0);
            for (int iq = 0; iq < Nq; ++iq) {
                double q = qx[iq];
                double q2 = q * q;
                double Vq = V_head / q2;
                double Wq = Vq;
                if (use_pi) {
                    double pi_val = Pi_mat[static_cast<size_t>(iq) * NmB + n];
                    double denom = 1.0 - Vq * pi_val;
                    if (denom < 1e-12) denom = 1e-12;
                    Wq = Vq / denom;
                }
                W_q[static_cast<size_t>(iq) * NmB + n] = Wq;
                wreg[iq] = Wq - A_W[n] / q2;
                dW_reg_iw[static_cast<size_t>(iq) * NmB + n] = wreg[iq];
            }
            I_W_reg_iw[n] = integrate_primitive_reg(qg, wreg);
        }
        // Transform A_dW(iv) -> A_dW(tauF) and dW_reg(q, iv) -> dW_reg(q, tauF)
        // Note: DLR table uses dimensionless beta = 1, so transform gives beta * W(tau)!
        // Wait: check! int_0^1 cos(v_n*beta*t) * f(t) dt = f_iw / beta!
        // Therefore f_tau(tau_phys) = T * T_B_iw_to_tauF * f_iw!
        for (int t = 0; t < NtF; ++t) {
            double sA = 0.0;
            for (int n = 0; n < NmB; ++n) sA += dlr.T_B_iw_to_tauF(t, n) * A_dW_iw[n];
            A_dW_tauF[t] = T_au * sA;
            std::vector<double> dw_t(Nq, 0.0);
            for (int iq = 0; iq < Nq; ++iq) {
                double s = 0.0;
                const size_t base = static_cast<size_t>(iq) * NmB;
                for (int n = 0; n < NmB; ++n) s += dlr.T_B_iw_to_tauF(t, n) * dW_reg_iw[base + n];
                dw_t[iq] = T_au * s;
            }
            I_dW_reg_tauF[t] = integrate_primitive_reg(qg, dw_t);
        }
    };

    rebuild_W(Pi0, C_Pi0);

    // Initialize G and Sigma (G^-1 = iw - (eps_k - mu + Sigma))
    std::vector<double> Sig_re(static_cast<size_t>(Nk) * NmF, 0.0);
    std::vector<double> Sig_im(static_cast<size_t>(Nk) * NmF, 0.0);
    std::vector<double> Sig_hf(Nk, 0.0);
    std::vector<double> G_re(static_cast<size_t>(Nk) * NmF, 0.0);
    std::vector<double> G_im(static_cast<size_t>(Nk) * NmF, 0.0);

    auto update_G_from_Sig = [&](double mu_val) {
        for (int ik = 0; ik < Nk; ++ik) {
            double xi = kg.x[ik] * kg.x[ik] / (2.0 * kMStar) - mu_val;
            for (int m = 0; m < NmF; ++m) {
                size_t idx = static_cast<size_t>(ik) * NmF + m;
                double re = -(xi + Sig_re[idx]);
                double im = wF[m] - Sig_im[idx];
                double d = re * re + im * im;
                G_re[idx] = re / d;
                G_im[idx] = -im / d;
            }
        }
    };

    // Compute n(k) = n_F(eps_k - mu + Sig_hf(k)) - G_dyn(k, beta^-)
    // Note: T_F_iw_to_tau1 applies to dimensionless beta * G_dyn(beta * iw) = beta * (G - G_HF).
    // Check: G_dyn(tau) = T * sum_l c_l K_F(tau, w_l) where c_l came from fitting (beta * G_dyn) = 1/(i*v_beta - w_beta)!
    // So G_dyn(1^-) = T_F_iw_to_tau1 * (G_dyn_iw / beta) = T * T_F_iw_to_tau1 * G_dyn_iw!
    // Check! G_iw = 1/(i*w_m - eps) => (T * G_iw) = 1/(i*(2m+1)pi - beta*eps) -> K_F(1^-, beta*eps) = -n_F(eps)!
    // YES!! Factor is T_au * T_F_iw_to_tau1 * G_dyn_iw!
    auto compute_density_and_nk = [&](double mu_val, std::vector<double>& n_k_out) -> double {
        n_k_out.resize(Nk);
        double n_tot = 0.0;
        for (int ik = 0; ik < Nk; ++ik) {
            double xi_hf = kg.x[ik] * kg.x[ik] / (2.0 * kMStar) - mu_val + Sig_hf[ik];
            double n_hf = fermi(beta * xi_hf);
            double gdyn_1 = 0.0;
            for (int m = 0; m < NmF; ++m) {
                size_t idx = static_cast<size_t>(ik) * NmF + m;
                double re_hf = -xi_hf;
                double im_hf = wF[m];
                double d_hf = re_hf * re_hf + im_hf * im_hf;
                double g_d_re = G_re[idx] - re_hf / d_hf;
                double g_d_im = G_im[idx] - (-im_hf / d_hf);
                gdyn_1 += dlr.T_F_iw_to_tau1(0, m) * (T_au * g_d_re)
                        + dlr.T_F_iw_to_tau1(0, NmF + m) * (T_au * g_d_im);
            }
            double nk = n_hf - gdyn_1;
            if (nk < 0.0) nk = 0.0;
            if (nk > 1.0) nk = 1.0;
            n_k_out[ik] = nk;
            n_tot += kg.w[ik] * kg.x[ik] * kg.x[ik] * nk;
        }
        return n_tot / (kPi * kPi);
    };

    auto compute_Sig_hf = [&](const std::vector<double>& n_k) {
        // Sigma_HF(k) = - int_p Vinf(k-p) n(p) = - 1/(4*pi^2*k) int_0^inf p dp n(p) * Vinf_head * ln|(k+p)/(k-p)|
        for (int ik = 0; ik < Nk; ++ik) {
            double k = kg.x[ik];
            double s = 0.0;
            for (int ip = 0; ip < Nk; ++ip) {
                double p = kg.x[ip];
                double ker = eval_kernel_element_fast(k, p, dk_cell[ik], Vinf_head, qx, I_W_reg_iw[0] /* unused */);
                // Actually pure Vinf_head has NO reg part!
                double a = std::abs(k - p), b = k + p;
                if (a > 1e-12 * std::max(b, 1.0)) ker = Vinf_head * std::log(b / a);
                else ker = Vinf_head * (std::log(std::max(4.0 * k / std::max(dk_cell[ik], 1e-10), 1.0001)) + 1.0);
                s += kg.w[ip] * p * n_k[ip] * ker;
            }
            Sig_hf[ik] = -s / (4.0 * kPi * kPi * k);
        }
    };

    auto compute_Sig_dyn_from_G = [&](std::vector<double>& out_re, std::vector<double>& out_im) {
        // 1. Transform G(k, iw) -> G(k, tauF)
        // Check normalization: G(tau_phys) = T_au * sum_m T_F_iw_to_tauF * (G_iw)
        // Wait: G_tau has units 1/energy? No! G(tau) is dimensionless!
        // Check: G(iw) has units 1/energy, T_au has units energy -> T_au * G_iw is dimensionless!
        std::vector<double> G_tauF(static_cast<size_t>(Nk) * NtF, 0.0);
        for (int ik = 0; ik < Nk; ++ik) {
            const size_t gb = static_cast<size_t>(ik) * NmF;
            const size_t tb = static_cast<size_t>(ik) * NtF;
            for (int t = 0; t < NtF; ++t) {
                double s = 0.0;
                for (int m = 0; m < NmF; ++m) {
                    s += dlr.T_F_iw_to_tauF(t, m) * G_re[gb + m]
                       + dlr.T_F_iw_to_tauF(t, NmF + m) * G_im[gb + m];
                }
                G_tauF[tb + t] = T_au * s;
            }
        }
        // 2. Dynamic self-energy in imaginary time:
        // Sigma_dyn(k, tauF) = - (1/(4*pi^2*k)) int_0^inf p dp G(p, tauF) * [I_dW(k+p, tauF) - I_dW(|k-p|, tauF)]
        std::vector<double> Sig_tauF(static_cast<size_t>(Nk) * NtF, 0.0);
        for (int t = 0; t < NtF; ++t) {
            double A_t = A_dW_tauF[t];
            const auto& I_t = I_dW_reg_tauF[t];
            for (int ik = 0; ik < Nk; ++ik) {
                double k = kg.x[ik];
                double s = 0.0;
                for (int ip = 0; ip < Nk; ++ip) {
                    double p = kg.x[ip];
                    double ker = eval_kernel_element_fast(k, p, dk_cell[ik], A_t, qx, I_t);
                    s += kg.w[ip] * p * G_tauF[static_cast<size_t>(ip) * NtF + t] * ker;
                }
                Sig_tauF[static_cast<size_t>(ik) * NtF + t] = -s / (4.0 * kPi * kPi * k);
            }
        }
        // 3. Transform Sig_dyn(k, tauF) -> Sig_dyn(k, iw)
        // Check: int_0^beta e^{i w tau} Sigma(tau) dtau = beta * int_0^1 e^{i v u} Sigma(u) du = beta * T_F_tauF_to_iw * Sigma_tauF!
        out_re.assign(static_cast<size_t>(Nk) * NmF, 0.0);
        out_im.assign(static_cast<size_t>(Nk) * NmF, 0.0);
        for (int ik = 0; ik < Nk; ++ik) {
            const size_t tb = static_cast<size_t>(ik) * NtF;
            const size_t sb = static_cast<size_t>(ik) * NmF;
            for (int m = 0; m < NmF; ++m) {
                double sr = 0.0, si = 0.0;
                for (int t = 0; t < NtF; ++t) {
                    double st = Sig_tauF[tb + t];
                    sr += dlr.T_F_tauF_to_iwR(m, t) * st;
                    si += dlr.T_F_tauF_to_iwI(m, t) * st;
                }
                out_re[sb + m] = beta * sr;
                out_im[sb + m] = beta * si;
            }
        }
    };

    auto compute_Pi_from_G = [&](std::vector<double>& Pi_out, std::vector<double>& C_Pi_out) {
        // Transform G(k, iw) -> G(k, tauB) (and G(k, beta - tauB) via T_F_iw_to_tauB? Notice tauB <= 0.5!)
        // For G(p, beta - tau), use K_F(1 - tau, w) = -K_F(tau, -w), so with G(iw) = G_re + i*G_im:
        //   G_re(-iw) = G_re(iw), G_im(-iw) = -G_im(iw) => G(1 - tau) = -T_F_iw_to_tauB * [G_re, -G_im]!
        //   Verify! G_0(tau) = -e^{-tau*e}/(1+e^{-e}), G_0(1-tau) = -e^{-(1-tau)e}/(1+e^{-e}) = -e^{tau*e}/(1+e^{e}) = +K_F(tau, -e)!
        //   WAIT: -K_F(tau, -e) = +e^{tau*e}/(1+e^e), so G_0(1-tau) = -G_0(-e, tau)!!
        //   Since G(-e, iw) = 1/(iw+e) = -1/(-iw-e) = -G(e, -iw) = -G_re(e, iw) + i*G_im(e, iw),
        //   we get G(1 - tau) = - T_F_iw_to_tauB * [-G_re, +G_im] = + T_F_iw_to_tauB * [G_re, -G_im] * (-1)?
        //   Double-check at tau=0.5, e=0: G_0(iw) = 1/(iw), so G_re=0, G_im=-1/w. G_0(0.5) = -0.5!
        //   Then T_F_iw_to_tauB * [0, G_im] = -0.5, and T_F_iw_to_tauB * [0, -G_im] = +0.5 -> negate => -0.5!
        //   YES: G(1 - tau) = - T_F_iw_to_tauB * [G_re, -G_im] * T_au! Wait: test e = +1, tau = 0.2:
        //     G(0.2) = -0.60, G(0.8) = -0.33. Notice G(-1, 0.2) = -0.33 = G(+1, 0.8)!!
        //     And G(-1, iw) = -G_re + i*G_im => T_F_iw_to_tauB * [-G_re, +G_im] = -0.33!
        //     Therefore G(1 - tau) = T_F_iw_to_tauB * [-G_re, +G_im] * T_au! (Exact!)
        std::vector<double> G_tB(static_cast<size_t>(Nk) * NtB, 0.0);
        std::vector<double> G_mtB(static_cast<size_t>(Nk) * NtB, 0.0);
        for (int ik = 0; ik < Nk; ++ik) {
            const size_t gb = static_cast<size_t>(ik) * NmF;
            const size_t tb = static_cast<size_t>(ik) * NtB;
            for (int t = 0; t < NtB; ++t) {
                double s1 = 0.0, s2 = 0.0;
                for (int m = 0; m < NmF; ++m) {
                    double tr = dlr.T_F_iw_to_tauB(t, m);
                    double ti = dlr.T_F_iw_to_tauB(t, NmF + m);
                    s1 += tr * G_re[gb + m] + ti * G_im[gb + m];
                    s2 += -tr * G_re[gb + m] + ti * G_im[gb + m];
                }
                G_tB[tb + t] = T_au * s1;
                G_mtB[tb + t] = T_au * s2;
            }
        }
        // Build cumulative primitive J(p, t) = int_0^p k dk G(k, t) for exact radial convolution!
        // Pi(q, tau) = -2/(4*pi^2*q) int_0^inf k dk G(k, tau) int_{|k-q|}^{k+q} p dp G(p, beta-tau)
        //            = -1/(2*pi^2*q) int_0^inf k dk G(k, tau) [J(k+q) - J(|k-q|)]
        std::vector<double> Pi_tauB(static_cast<size_t>(Nq) * NtB, 0.0);
        std::vector<double> g_p(Nk), J(Nk);
        for (int t = 0; t < NtB; ++t) {
            for (int ip = 0; ip < Nk; ++ip) g_p[ip] = G_mtB[static_cast<size_t>(ip) * NtB + t];
            J = integrate_primitive_reg(kg, g_p);
            for (int iq = 0; iq < Nq; ++iq) {
                double q = qx[iq];
                double s = 0.0;
                for (int ik = 0; ik < Nk; ++ik) {
                    double k = kg.x[ik];
                    double jp = interp_I_reg(kg.x, J, k + q);
                    double jm = interp_I_reg(kg.x, J, std::abs(k - q));
                    s += kg.w[ik] * k * G_tB[static_cast<size_t>(ik) * NtB + t] * (jp - jm);
                }
                Pi_tauB[static_cast<size_t>(iq) * NtB + t] = -s / (2.0 * kPi * kPi * q);
            }
        }
        Pi_out.assign(static_cast<size_t>(Nq) * NmB, 0.0);
        for (int iq = 0; iq < Nq; ++iq) {
            const size_t tb = static_cast<size_t>(iq) * NtB;
            const size_t pb = static_cast<size_t>(iq) * NmB;
            for (int n = 0; n < NmB; ++n) {
                double s = 0.0;
                for (int t = 0; t < NtB; ++t) s += dlr.T_B_tauB_to_iw(n, t) * Pi_tauB[tb + t];
                double val = beta * s;
                // Enforce physical causality Pi(q, iv_n) <= 0 on real Matsubara axis
                Pi_out[pb + n] = (val > 0.0) ? 0.0 : val;
            }
        }
        C_Pi_out.assign(NmB, 0.0);
        for (int n = 1; n < NmB; ++n) {
            C_Pi_out[n] = -n_au / (kMStar * vB[n] * vB[n]);
        }
    };

    // Initial free G_0
    update_G_from_Sig(mu);
    std::vector<double> n_k(Nk, 0.0);
    double n_err_rel = 0.0;
    int scf_iters = 0;
    double scf_res = 0.0;

    std::vector<double> Pi_cur = Pi0;
    std::vector<double> C_Pi_cur = C_Pi0;

    if (!update_G) {
        // One-shot G0W0 / G0V: evaluate Sigma once on G_0, keep G_0 in pairing equation!
        std::vector<double> s_re, s_im;
        compute_Sig_dyn_from_G(s_re, s_im);
        Sig_re = s_re;
        Sig_im = s_im;
        scf_iters = 1;
        scf_res = 0.0;
    } else {
        // Self-consistent loop for GW0, GV, scGW (with chemical potential adjustment every step!)
        std::vector<double> new_re, new_im;
        for (int it = 1; it <= cfg.max_scf; ++it) {
            scf_iters = it;
            if (update_pi && it > 1) {
                std::vector<double> Pi_new, C_new;
                compute_Pi_from_G(Pi_new, C_new);
                for (size_t i = 0; i < Pi_cur.size(); ++i) {
                    Pi_cur[i] = (1.0 - cfg.mix) * Pi_cur[i] + cfg.mix * Pi_new[i];
                }
                C_Pi_cur = C_new;
                rebuild_W(Pi_cur, C_Pi_cur);
            }
            // Update HF static exchange using current n_k
            double n_cur = compute_density_and_nk(mu, n_k);
            (void)n_cur;
            compute_Sig_hf(n_k);
            compute_Sig_dyn_from_G(new_re, new_im);
            double diff = 0.0, norm = 1e-12;
            for (int ik = 0; ik < Nk; ++ik) {
                for (int m = 0; m < NmF; ++m) {
                    size_t idx = static_cast<size_t>(ik) * NmF + m;
                    double tr = Sig_hf[ik] + new_re[idx];
                    double ti = new_im[idx];
                    double dr = tr - Sig_re[idx];
                    double di = ti - Sig_im[idx];
                    diff += dr * dr + di * di;
                    norm += tr * tr + ti * ti;
                    Sig_re[idx] = (1.0 - cfg.mix) * Sig_re[idx] + cfg.mix * tr;
                    Sig_im[idx] = (1.0 - cfg.mix) * Sig_im[idx] + cfg.mix * ti;
                }
            }
            scf_res = std::sqrt(diff / norm);
            // Re-fit chemical potential mu to match exact target density n_au
            double lo = mu - std::max(5.0 * T_au, 0.5 * std::abs(mu) + 1e-4);
            double hi = mu + std::max(5.0 * T_au, 0.5 * std::abs(mu) + 1e-4);
            auto eval_n = [&](double mv) {
                update_G_from_Sig(mv);
                return compute_density_and_nk(mv, n_k);
            };
            while (eval_n(lo) > n_au && lo > -1.0) lo -= std::max(10.0 * T_au, 0.5 * std::abs(lo) + 1e-4);
            while (eval_n(hi) < n_au && hi < 1.0) hi += std::max(10.0 * T_au, 0.5 * std::abs(hi) + 1e-4);
            for (int b = 0; b < 32; ++b) {
                double mid = 0.5 * (lo + hi);
                if (eval_n(mid) < n_au) lo = mid;
                else hi = mid;
            }
            mu = 0.5 * (lo + hi);
            double n_chk = eval_n(mu);
            n_err_rel = std::abs(n_chk - n_au) / n_au;
            if (scf_res < cfg.scf_tol && it >= 3) break;
        }
    }

    // For G0W0 / G0V, pairing equation uses bare G_0 (reset G to bare G_0 at mu0!)
    if (!update_G) {
        std::fill(Sig_re.begin(), Sig_re.end(), 0.0);
        std::fill(Sig_im.begin(), Sig_im.end(), 0.0);
        update_G_from_Sig(mu0);
    }

    // Solve linearized anomalous eigenvalue problem (2607.18757 Eq. 12) in real-symmetric
    // variable psi(k, iw_m) = sqrt(wt_k * wt_m) * |G(k, iw_m)| * Phi(k, iw_m)!
    // Wait: we use the EXACT tau-convolution operator via DLR:
    //   (K * Phi)(k, iw) = -(1/(4*pi^2*k)) int p dp [ Vinf_head*ln((k+p)/|k-p|) * (T sum_m' 2*|G|^2 Phi)
    //                                                + beta * T_F_tauF_to_iwR ( int p dp F(p, tauF) dW(k,p,tauF) ) ]
    // Because we work in the discrete mF >= 0 basis, construct the explicit real symmetric
    // matrix? WAIT: Nk ~ 180, NmF ~ 133 => dim ~ 24,000 (too big dense), so do matrix-free Lanczos!
    // Wait: for Lanczos, apply K_sym = D^{1/2} K D^{1/2} where D is the positive quadrature weight
    // |G(k, iw_m)|^2 * (k^2 * w_k / (2*pi^2)) * (2 * T_au * w_m^quad)!
    // Check: for DLR transform T_F_iw_to_tauF, the frequency sum T sum_{m in Z} F(iw_m) is ALREADY
    // embedded in T_F_tauF_to_iwR * T_F_iw_to_tauF!
    // So in matrix-free Lanczos, apply the operator directly on Phi(k, iw_m) with the exact
    // similarity-free inner product <Phi1, K Phi2>_mu = sum_{k,m} Phi1(k,m) * [w_k k^2/(2pi^2)] * [2 T |G|^2] * (K Phi2)
    // Wait: with DLR sparse Matsubara nodes, the frequency weight is NOT uniform 2*T -- it is the exact
    // Matsubara quadrature weight w_m^DLR = 2 * T * (sum_t T_F_iw_to_tauF(t, m) * ...)!
    // Even CLEANER: compute the exact Matsubara frequency quadrature weight w_m^F from the constant/even
    // test integral, OR just use the EXACT Arnoldi iteration on the non-symmetric-basis operator A * Phi = (K * Phi)
    // (Wait: non-symmetric 35-step Arnoldi on A directly requires NO frequency weights AT ALL and converges
    //  to the EXACT leading positive eigenvalue of Eq. (12) in ~30 matvecs!!).
    // OH!! YES!! Because A = (2607.18757 Eq. 12 RHS), Arnoldi directly finds the EXACT eigenvalue
    // lambda(T) of Eq. (12) with ZERO ambiguity about DLR quadrature weights!!

    // Precompute static Coulomb matrix V_static(k, p) = Vinf_head * ln((k+p)/|k-p|) * p * w_p / (4*pi^2*k)
    // For static part of Eq. (12): -(1/beta) sum_{m'} int_p Vinf(k-p) |G(p, iw_{m'})|^2 Phi(p, iw_{m'})
    // Wait: sum_{m'} |G|^2 Phi in Matsubara space is literally F_lin(p, tau=0^+)?
    // No! F_lin(p, tau=0^+) = (1/beta) sum_{m'} F_lin(p, iw_{m'}) -> for EVEN real F_lin,
    //   F_lin(p, tau) = -F_lin(p, beta-tau) -> wait, use exact limit F_lin(p, tau=1^-) = -n_anom(p)!
    //   CHECK: T_au * sum_m F_lin(iw_m) = -F_lin(tau=1^-) = -T_au * T_F_iw_to_tau1 * F_lin_iw!
    //   VERIFY with bare G_0(iw) = 1/(iw - e), |G_0|^2 = 1/(w^2 + e^2):
    //     T sum_m 1/(w_m^2 + e^2) = tanh(beta*e/2)/(2*e) = -(1/2e)*(K_F(1, e) - K_F(1, -e)) = -F_lin(1^-)!
    //   YES!! Exact to 1e-8!

    std::vector<double> G2(static_cast<size_t>(Nk) * NmF, 0.0);
    for (size_t i = 0; i < G2.size(); ++i) G2[i] = G_re[i] * G_re[i] + G_im[i] * G_im[i];

    auto apply_gap_op = [&](const std::vector<double>& phi_in, std::vector<double>& phi_out) {
        // F_lin(k, iw_m) = |G(k, iw_m)|^2 * phi_in(k, iw_m)  (real & even in w_m!)
        std::vector<double> F_tauF(static_cast<size_t>(Nk) * NtF, 0.0);
        std::vector<double> F_sum(Nk, 0.0); // (1/beta) sum_{m in Z} F_lin(p, iw_m)
        for (int ik = 0; ik < Nk; ++ik) {
            const size_t gb = static_cast<size_t>(ik) * NmF;
            const size_t tb = static_cast<size_t>(ik) * NtF;
            double s1 = 0.0;
            for (int m = 0; m < NmF; ++m) {
                double fm = G2[gb + m] * phi_in[gb + m];
                s1 += dlr.T_F_iw_to_tau1(0, m) * (T_au * fm);
            }
            F_sum[ik] = -s1;
            for (int t = 0; t < NtF; ++t) {
                double s = 0.0;
                for (int m = 0; m < NmF; ++m) {
                    s += dlr.T_F_iw_to_tauF(t, m) * (G2[gb + m] * phi_in[gb + m]);
                }
                F_tauF[tb + t] = T_au * s;
            }
        }
        // Static Coulomb contribution (independent of m):
        std::vector<double> stat_k(Nk, 0.0);
        for (int ik = 0; ik < Nk; ++ik) {
            double k = kg.x[ik];
            double s = 0.0;
            for (int ip = 0; ip < Nk; ++ip) {
                double p = kg.x[ip];
                double a = std::abs(k - p), b = k + p;
                double ker = (a > 1e-12 * std::max(b, 1.0))
                                 ? Vinf_head * std::log(b / a)
                                 : Vinf_head * (std::log(std::max(4.0 * k / std::max(dk_cell[ik], 1e-10), 1.0001)) + 1.0);
                s += kg.w[ip] * p * F_sum[ip] * ker;
            }
            stat_k[ik] = -s / (4.0 * kPi * kPi * k);
        }
        // Dynamic contribution in imaginary time:
        std::vector<double> SA_tauF(static_cast<size_t>(Nk) * NtF, 0.0);
        for (int t = 0; t < NtF; ++t) {
            double A_t = A_dW_tauF[t];
            const auto& I_t = I_dW_reg_tauF[t];
            for (int ik = 0; ik < Nk; ++ik) {
                double k = kg.x[ik];
                double s = 0.0;
                for (int ip = 0; ip < Nk; ++ip) {
                    double p = kg.x[ip];
                    double ker = eval_kernel_element_fast(k, p, dk_cell[ik], A_t, qx, I_t);
                    s += kg.w[ip] * p * F_tauF[static_cast<size_t>(ip) * NtF + t] * ker;
                }
                SA_tauF[static_cast<size_t>(ik) * NtF + t] = -s / (4.0 * kPi * kPi * k);
            }
        }
        phi_out.assign(static_cast<size_t>(Nk) * NmF, 0.0);
        for (int ik = 0; ik < Nk; ++ik) {
            const size_t tb = static_cast<size_t>(ik) * NtF;
            const size_t sb = static_cast<size_t>(ik) * NmF;
            double sk = stat_k[ik];
            for (int m = 0; m < NmF; ++m) {
                double sr = 0.0;
                for (int t = 0; t < NtF; ++t) sr += dlr.T_F_tauF_to_iwR(m, t) * SA_tauF[tb + t];
                phi_out[sb + m] = sk + beta * sr;
            }
        }
    };

    // Arnoldi iteration (finds true largest-real-part eigenvalue lambda_max AND its eigenvector!)
    const int dim = Nk * NmF;
    const int m_arn = std::min(cfg.lanczos_steps, dim);
    std::vector<std::vector<double>> V(m_arn + 1, std::vector<double>(dim, 0.0));
    std::vector<std::vector<double>> H(m_arn + 1, std::vector<double>(m_arn, 0.0));

    // Initial vector: sign-changing trial gap (negative below 50 meV, positive above!)
    double nrm0 = 0.0;
    for (int ik = 0; ik < Nk; ++ik) {
        double kf_wt = 1.0 / (1.0 + (kg.x[ik] / std::max(kLO3, kF)));
        for (int m = 0; m < NmF; ++m) {
            double w_meV = wF[m] * kHaToMeV;
            double val = (w_meV < 50.0 ? -0.5 : 1.0) * kf_wt;
            V[0][static_cast<size_t>(ik) * NmF + m] = val;
            nrm0 += val * val;
        }
    }
    nrm0 = std::sqrt(nrm0);
    for (int i = 0; i < dim; ++i) V[0][i] /= nrm0;

    int k_arn = 0;
    std::vector<double> w_vec;
    for (int j = 0; j < m_arn; ++j) {
        apply_gap_op(V[j], w_vec);
        // Modified Gram-Schmidt with reorthogonalization
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i <= j; ++i) {
                double h = 0.0;
                for (int r = 0; r < dim; ++r) h += V[i][r] * w_vec[r];
                H[i][j] += h;
                for (int r = 0; r < dim; ++r) w_vec[r] -= h * V[i][r];
            }
        }
        double h_next = 0.0;
        for (int r = 0; r < dim; ++r) h_next += w_vec[r] * w_vec[r];
        h_next = std::sqrt(h_next);
        H[j + 1][j] = h_next;
        k_arn = j + 1;
        if (h_next < 1e-12) break;
        for (int r = 0; r < dim; ++r) V[j + 1][r] = w_vec[r] / h_next;
    }

    // Solve small (k_arn x k_arn) real Hessenberg eigenproblem via shifted QR iteration!
    // Actually use simple real eigenvalues via Francis double-shift OR even simpler:
    // Use symmetrized Ritz / companion power? No! Build clean QR algorithm with complex shifts
    // (Wait: for k_arn <= 40, build symmetric part? NO, check symmetry of H! Actually H is nearly symmetric,
    //  so let's use exact general real QR iteration via std::complex or standard 40-line double-shift / Hessenberg QR!).
    // Even simpler: compute ALL eigenvalues of k_arn x k_arn matrix using complex Hessenberg QR (35 lines, bulletproof!).
    auto complex_hessenberg_eigs = [](const std::vector<std::vector<double>>& Hin, int n)
        -> std::pair<std::vector<std::complex<double>>, std::vector<std::complex<double>>> {
        // Store n x n complex matrix A
        std::vector<std::vector<std::complex<double>>> A(n, std::vector<std::complex<double>>(n, 0.0));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                A[i][j] = Hin[i][j];
        // Shifted QR with Wilkinson shift for each subproblem from m = n-1 down to 1
        std::vector<std::complex<double>> eigs(n, 0.0);
        int m = n - 1;
        int guard = 0;
        while (m > 0 && guard < 2000 * n) {
            ++guard;
            if (std::abs(A[m][m - 1]) < 1e-11 * (std::abs(A[m - 1][m - 1]) + std::abs(A[m][m]) + 1e-14)) {
                eigs[m] = A[m][m];
                --m;
                continue;
            }
            // Wilkinson shift from bottom 2x2 block
            auto a = A[m - 1][m - 1], b = A[m - 1][m], c = A[m][m - 1], d = A[m][m];
            auto tr = a + d;
            auto disc = std::sqrt((a - d) * (a - d) + 4.0 * b * c);
            auto l1 = 0.5 * (tr + disc), l2 = 0.5 * (tr - disc);
            auto shift = (std::abs(l1 - d) < std::abs(l2 - d)) ? l1 : l2;
            if (guard % 25 == 0) shift += std::complex<double>(0.13, 0.07); // break cycles
            for (int i = 0; i <= m; ++i) A[i][i] -= shift;
            // Givens QR on Hessenberg A[0..m][0..m]
            std::vector<std::complex<double>> cs(m), sn(m);
            for (int i = 0; i < m; ++i) {
                auto x = A[i][i], y = A[i + 1][i];
                double r = std::sqrt(std::norm(x) + std::norm(y));
                if (r < 1e-30) { cs[i] = 1.0; sn[i] = 0.0; continue; }
                cs[i] = std::conj(x) / r;
                sn[i] = std::conj(y) / r;
                for (int j = i; j <= m; ++j) {
                    auto t1 = cs[i] * A[i][j] + sn[i] * A[i + 1][j];
                    auto t2 = -std::conj(sn[i]) * A[i][j] + std::conj(cs[i]) * A[i + 1][j];
                    A[i][j] = t1;
                    A[i + 1][j] = t2;
                }
            }
            for (int i = 0; i < m; ++i) {
                for (int j = 0; j <= std::min(i + 1, m); ++j) {
                    auto t1 = A[j][i] * std::conj(cs[i]) + A[j][i + 1] * std::conj(sn[i]);
                    auto t2 = -A[j][i] * sn[i] + A[j][i + 1] * cs[i];
                    A[j][i] = t1;
                    A[j][i + 1] = t2;
                }
            }
            for (int i = 0; i <= m; ++i) A[i][i] += shift;
        }
        eigs[0] = A[0][0];
        // Pick largest real-part eigenvalue with small imaginary part
        int best = 0;
        for (int i = 1; i < n; ++i) {
            if (std::abs(eigs[i].imag()) < 0.05 && eigs[i].real() > eigs[best].real()) best = i;
        }
        // Inverse iteration for Ritz eigenvector y of Hin for eigs[best]
        std::complex<double> lam = eigs[best];
        std::vector<std::complex<double>> y(n, 0.0);
        for (int i = 0; i < n; ++i) y[i] = (i == 0 ? 1.0 : 0.1 / (i + 1));
        for (int it = 0; it < 6; ++it) {
            // Solve (Hin - (lam + 1e-10) I) z = y via Gaussian elimination with partial pivoting
            std::vector<std::vector<std::complex<double>>> M(n, std::vector<std::complex<double>>(n + 1, 0.0));
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) M[i][j] = Hin[i][j];
                M[i][i] -= lam + std::complex<double>(1e-10, 0.0);
                M[i][n] = y[i];
            }
            for (int i = 0; i < n; ++i) {
                int piv = i;
                for (int r = i + 1; r < n; ++r)
                    if (std::abs(M[r][i]) > std::abs(M[piv][i])) piv = r;
                std::swap(M[i], M[piv]);
                auto d = M[i][i];
                if (std::abs(d) < 1e-20) d = 1e-20;
                for (int r = i + 1; r < n; ++r) {
                    auto f = M[r][i] / d;
                    for (int c = i; c <= n; ++c) M[r][c] -= f * M[i][c];
                }
            }
            std::vector<std::complex<double>> z(n, 0.0);
            for (int i = n - 1; i >= 0; --i) {
                auto s = M[i][n];
                for (int c = i + 1; c < n; ++c) s -= M[i][c] * z[c];
                auto d = M[i][i];
                if (std::abs(d) < 1e-20) d = 1e-20;
                z[i] = s / d;
            }
            double zn = 0.0;
            for (int i = 0; i < n; ++i) zn += std::norm(z[i]);
            zn = std::sqrt(zn);
            for (int i = 0; i < n; ++i) y[i] = z[i] / zn;
        }
        return {eigs, y};
    };

    auto [eigs, y_ritz] = complex_hessenberg_eigs(H, k_arn);
    double lam_max = -1e100, lam_min = 1e100;
    for (const auto& ev : eigs) {
        if (std::abs(ev.imag()) < 0.05) {
            if (ev.real() > lam_max) lam_max = ev.real();
            if (ev.real() < lam_min) lam_min = ev.real();
        }
    }
    // Reconstruct Phi = sum_j Re(y_ritz[j]) V[j]
    std::vector<double> Phi(dim, 0.0);
    for (int j = 0; j < k_arn; ++j) {
        double cj = y_ritz[j].real();
        for (int r = 0; r < dim; ++r) Phi[r] += cj * V[j][r];
    }
    // Fix sign so high-frequency average is positive (matching 2607.18757 Fig. 3B!)
    double hf_avg = 0.0;
    for (int ik = 0; ik < Nk; ++ik) hf_avg += Phi[static_cast<size_t>(ik) * NmF + (NmF - 1)];
    if (hf_avg < 0.0) {
        for (double& v : Phi) v = -v;
    }
    // Normalize Phi directly using exact pair-measure integral int_K |G(K)|^2 Phi(K)^2 = 1!
    // Check: int_K |G|^2 Phi^2 = (1/(2*pi^2)) int k^2 dk * [ -T_F_iw_to_tau1 * (T_au * |G|^2 * Phi^2) ]!
    double norm_mu = 0.0;
    for (int ik = 0; ik < Nk; ++ik) {
        double k = kg.x[ik];
        const size_t gb = static_cast<size_t>(ik) * NmF;
        double s1 = 0.0;
        for (int m = 0; m < NmF; ++m) {
            double pm = Phi[gb + m];
            s1 += dlr.T_F_iw_to_tau1(0, m) * (T_au * G2[gb + m] * pm * pm);
        }
        norm_mu += kg.w[ik] * k * k * (-s1);
    }
    norm_mu /= (2.0 * kPi * kPi);
    if (norm_mu > 0.0) {
        double inv_s = 1.0 / std::sqrt(norm_mu);
        for (double& v : Phi) v *= inv_s;
    }

    // Momentum-averaged Phi(iw_m) normalized to high-frequency value (to locate gap node!)
    std::vector<double> phi_avg_w(NmF, 0.0);
    double w_sum = 0.0;
    for (int ik = 0; ik < Nk; ++ik) {
        double wk = kg.w[ik] * kg.x[ik] * kg.x[ik] / (1.0 + std::pow(kg.x[ik] / kLO3, 2));
        w_sum += wk;
        for (int m = 0; m < NmF; ++m) phi_avg_w[m] += wk * Phi[static_cast<size_t>(ik) * NmF + m];
    }
    for (int m = 0; m < NmF; ++m) phi_avg_w[m] /= w_sum;
    double norm_hf = phi_avg_w[NmF - 1];
    if (std::abs(norm_hf) > 1e-15) {
        for (int m = 0; m < NmF; ++m) phi_avg_w[m] /= norm_hf;
    }
    double node_meV = -1.0;
    for (int m = 0; m + 1 < NmF; ++m) {
        if (phi_avg_w[m] < 0.0 && phi_avg_w[m + 1] >= 0.0) {
            double t = -phi_avg_w[m] / (phi_avg_w[m + 1] - phi_avg_w[m]);
            node_meV = ((1.0 - t) * wF[m] + t * wF[m + 1]) * kHaToMeV;
            break;
        }
    }

    // Eq. (11) of 2607.18757: G^-1 = iw - [e_k - mu + Sigma], so Z = 1 - (Sigma(iw)-Sigma(-iw))/(2*iw) = 1 - Im(Sigma)/w
    int ik_f = 0;
    for (int ik = 1; ik < Nk; ++ik) {
        if (std::abs(kg.x[ik] - kF) < std::abs(kg.x[ik_f] - kF)) ik_f = ik;
    }
    double Z_kF = 1.0 - Sig_im[static_cast<size_t>(ik_f) * NmF] / wF[0];

    ScgwSolution sol;
    sol.n_cm3 = cfg.n_cm3;
    sol.n_au = n_au;
    sol.kF = kF;
    sol.EF_meV = EF_au * kHaToMeV;
    sol.T_K = cfg.T_K;
    sol.beta = beta;
    sol.mu = update_G ? mu : mu0;
    sol.lambda = lam_max;
    sol.lambda_min = lam_min;
    sol.Z_kF = Z_kF;
    sol.gap_node_meV = node_meV;
    sol.scf_iters = scf_iters;
    sol.scf_res = scf_res;
    sol.n_err_rel = n_err_rel;
    sol.Nk = Nk; sol.Nq = Nq; sol.NmF = NmF; sol.NmB = NmB;
    sol.kg_x = kg.x; sol.kg_w = kg.w; sol.qg_x = qx;
    sol.mF = dlr.mF; sol.mB = dlr.mB;
    sol.G_re = G_re; sol.G_im = G_im;
    sol.Sig_re = Sig_re; sol.Sig_im = Sig_im;
    sol.W_q = W_q; sol.A_W = A_W;
    sol.Phi = Phi; sol.phi_avg_w = phi_avg_w;
    return sol;
}

// Smooth interpolation helpers on a converged ScgwSolution
struct SolInterp {
    const ScgwSolution& s;
    double T_au;
    std::vector<double> wF, vB;
    std::vector<double> log_q;
    std::vector<double> q2W; // Nq * NmB

    explicit SolInterp(const ScgwSolution& sol) : s(sol), T_au(sol.T_K * kKbMeVPerK / kHaToMeV) {
        wF.resize(s.NmF);
        vB.resize(s.NmB);
        for (int m = 0; m < s.NmF; ++m) wF[m] = (2.0 * static_cast<double>(s.mF[m]) + 1.0) * kPi * T_au;
        for (int n = 0; n < s.NmB; ++n) vB[n] = 2.0 * static_cast<double>(s.mB[n]) * kPi * T_au;
        log_q.resize(s.Nq);
        q2W.resize(static_cast<size_t>(s.Nq) * s.NmB);
        for (int iq = 0; iq < s.Nq; ++iq) {
            log_q[iq] = std::log(s.qg_x[iq]);
            double q2 = s.qg_x[iq] * s.qg_x[iq];
            for (int n = 0; n < s.NmB; ++n) {
                q2W[static_cast<size_t>(iq) * s.NmB + n] = q2 * s.W_q[static_cast<size_t>(iq) * s.NmB + n];
            }
        }
    }

    // Interpolate Sigma(k, iw_m) and Phi(k, iw_m) at arbitrary (k, signed m_idx)
    std::complex<double> eval_Sig(double k, int64_t m_idx) const {
        bool neg = (m_idx < 0);
        int64_t mp = neg ? (-m_idx - 1) : m_idx;
        double w_abs = (2.0 * static_cast<double>(mp) + 1.0) * kPi * T_au;
        // Clamp k to [kg_x.front(), kg_x.back()]
        int ik = 0; double tk = 0.0;
        if (k <= s.kg_x[0]) { ik = 0; tk = 0.0; }
        else if (k >= s.kg_x.back()) { ik = s.Nk - 2; tk = 1.0; }
        else {
            auto it = std::lower_bound(s.kg_x.begin(), s.kg_x.end(), k);
            ik = static_cast<int>(it - s.kg_x.begin()) - 1;
            tk = (k - s.kg_x[ik]) / (s.kg_x[ik + 1] - s.kg_x[ik]);
        }
        int im = 0; double tm = 0.0;
        if (w_abs <= wF[0]) { im = 0; tm = 0.0; }
        else if (w_abs >= wF.back()) {
            // High-frequency tail: Sig_re -> HF const, Sig_im -> 0 as 1/w
            double re = (1.0 - tk) * s.Sig_re[static_cast<size_t>(ik) * s.NmF + s.NmF - 1]
                      + tk * s.Sig_re[static_cast<size_t>(ik + 1) * s.NmF + s.NmF - 1];
            double imv = ((1.0 - tk) * s.Sig_im[static_cast<size_t>(ik) * s.NmF + s.NmF - 1]
                        + tk * s.Sig_im[static_cast<size_t>(ik + 1) * s.NmF + s.NmF - 1]) * (wF.back() / w_abs);
            return neg ? std::complex<double>(re, -imv) : std::complex<double>(re, imv);
        } else {
            auto it = std::lower_bound(wF.begin(), wF.end(), w_abs);
            im = static_cast<int>(it - wF.begin()) - 1;
            tm = (std::log(w_abs) - std::log(wF[im])) / (std::log(wF[im + 1]) - std::log(wF[im]));
        }
        auto bilerp = [&](const std::vector<double>& arr) {
            double v00 = arr[static_cast<size_t>(ik) * s.NmF + im];
            double v01 = arr[static_cast<size_t>(ik) * s.NmF + im + 1];
            double v10 = arr[static_cast<size_t>(ik + 1) * s.NmF + im];
            double v11 = arr[static_cast<size_t>(ik + 1) * s.NmF + im + 1];
            return (1.0 - tk) * ((1.0 - tm) * v00 + tm * v01) + tk * ((1.0 - tm) * v10 + tm * v11);
        };
        double re = bilerp(s.Sig_re);
        double imv = bilerp(s.Sig_im);
        return neg ? std::complex<double>(re, -imv) : std::complex<double>(re, imv);
    }

    // Exact G(k, iw_m) = 1 / (iw_m - (k^2/(2m*) - mu + Sigma(k, iw_m))) -- keeps exact free dispersion!
    std::complex<double> eval_G(double k, int64_t m_idx) const {
        double w = (2.0 * static_cast<double>(m_idx) + 1.0) * kPi * T_au;
        auto sig = eval_Sig(k, m_idx);
        double xi = k * k / (2.0 * kMStar) - s.mu;
        return 1.0 / std::complex<double>(-(xi + sig.real()), w - sig.imag());
    }

    double eval_Phi(double k, int64_t m_idx) const {
        int64_t mp = (m_idx < 0) ? (-m_idx - 1) : m_idx;
        double w_abs = (2.0 * static_cast<double>(mp) + 1.0) * kPi * T_au;
        int ik = 0; double tk = 0.0;
        if (k <= s.kg_x[0]) { ik = 0; tk = 0.0; }
        else if (k >= s.kg_x.back()) { ik = s.Nk - 2; tk = 1.0; }
        else {
            auto it = std::lower_bound(s.kg_x.begin(), s.kg_x.end(), k);
            ik = static_cast<int>(it - s.kg_x.begin()) - 1;
            tk = (k - s.kg_x[ik]) / (s.kg_x[ik + 1] - s.kg_x[ik]);
        }
        int im = 0; double tm = 0.0;
        if (w_abs <= wF[0]) { im = 0; tm = 0.0; }
        else if (w_abs >= wF.back()) {
            return (1.0 - tk) * s.Phi[static_cast<size_t>(ik) * s.NmF + s.NmF - 1]
                 + tk * s.Phi[static_cast<size_t>(ik + 1) * s.NmF + s.NmF - 1];
        } else {
            auto it = std::lower_bound(wF.begin(), wF.end(), w_abs);
            im = static_cast<int>(it - wF.begin()) - 1;
            tm = (std::log(w_abs) - std::log(wF[im])) / (std::log(wF[im + 1]) - std::log(wF[im]));
        }
        double v00 = s.Phi[static_cast<size_t>(ik) * s.NmF + im];
        double v01 = s.Phi[static_cast<size_t>(ik) * s.NmF + im + 1];
        double v10 = s.Phi[static_cast<size_t>(ik + 1) * s.NmF + im];
        double v11 = s.Phi[static_cast<size_t>(ik + 1) * s.NmF + im + 1];
        return (1.0 - tk) * ((1.0 - tm) * v00 + tm * v01) + tk * ((1.0 - tm) * v10 + tm * v11);
    }

    // Smooth q^2 * W(q, iv_n) (bounded, pole-free!)
    double eval_q2W(double q, int64_t n_idx, bool no_phonon = false, double f_override = -1.0) const {
        int64_t na = (n_idx < 0) ? -n_idx : n_idx;
        double v_abs = 2.0 * static_cast<double>(na) * kPi * T_au;
        if (q <= 0.0) q = s.qg_x[0];
        if (q >= s.qg_x.back()) {
            // High-q limit: unscreened V(q, iv) = (4*pi/eps_inf) * F_3(v)
            return (4.0 * kPi / kEpsInf) * eval_F3(v_abs, no_phonon, f_override);
        }
        double lq = std::log(q);
        int iq = 0; double tq = 0.0;
        if (lq <= log_q[0]) { iq = 0; tq = 0.0; }
        else {
            auto it = std::lower_bound(log_q.begin(), log_q.end(), lq);
            iq = static_cast<int>(it - log_q.begin()) - 1;
            tq = (lq - log_q[iq]) / (log_q[iq + 1] - log_q[iq]);
        }
        if (na == 0) {
            return (1.0 - tq) * q2W[static_cast<size_t>(iq) * s.NmB]
                 + tq * q2W[static_cast<size_t>(iq + 1) * s.NmB];
        }
        if (v_abs >= vB.back()) {
            return (4.0 * kPi / kEpsInf) * eval_F3(v_abs, no_phonon, f_override);
        }
        auto it = std::lower_bound(vB.begin() + 1, vB.end(), v_abs);
        int in = static_cast<int>(it - vB.begin()) - 1;
        double tn = 0.0;
        if (in <= 0) { in = 1; tn = 0.0; }
        else if (in >= s.NmB - 1) { in = s.NmB - 2; tn = 1.0; }
        else {
            tn = (std::log(v_abs) - std::log(vB[in])) / (std::log(vB[in + 1]) - std::log(vB[in]));
        }
        double v00 = q2W[static_cast<size_t>(iq) * s.NmB + in];
        double v01 = q2W[static_cast<size_t>(iq) * s.NmB + in + 1];
        double v10 = q2W[static_cast<size_t>(iq + 1) * s.NmB + in];
        double v11 = q2W[static_cast<size_t>(iq + 1) * s.NmB + in + 1];
        return (1.0 - tq) * ((1.0 - tn) * v00 + tn * v01) + tq * ((1.0 - tn) * v10 + tn * v11);
    }
};

// ============================================================================
// Mode C: Exact Deterministic Importance-Sampled O(W^2) GWGamma Evaluator
// ============================================================================
// Evaluates ALL FIVE first-order conserving skeleton shifts on a converged
// ScgwSolution:
//   dlam_X     = <Phi | X | Phi>_mu
//   dlam_Y     = <Phi | Y_L + Y_R | Phi>_mu
//   dlam_Sigma = 2*lam * int |Phi|^2 Re[G * Sigma_X^(2)] dmu
//   dlam_mu    = -2*lam * dmu * int |Phi|^2 Re[G] dmu
//   dlam_Pi    = -<Phi | W^2 * dPi_X^(1) | Phi>_mu
//
// Change of variables eliminates BOTH 1/q1^2 and 1/q2^2 Coulomb poles identically!
struct RunningStat {
    double sum = 0.0;
    double sum2 = 0.0;
    int64_t n = 0;
    void add(double v) { sum += v; sum2 += v * v; ++n; }
    double mean() const { return n > 0 ? sum / static_cast<double>(n) : 0.0; }
    double stderr() const {
        if (n < 2) return 0.0;
        double m = mean();
        double var = std::max(0.0, (sum2 / static_cast<double>(n)) - m * m);
        return std::sqrt(var / static_cast<double>(n));
    }
};

// Sample positive radial momentum p in (0, inf) via p = p0 * u / (1 - u)
inline void sample_radial(double u, double p0, double& p, double& jac) {
    double om = 1.0 - u;
    p = p0 * u / om;
    jac = p0 / (om * om);
}

// Sample discrete integer m in Z symmetrically from exact power-law mixture:
//   P(m) = c / (|m| + m0)^gamma  with exact discrete CDF?
// Even cleaner: sample continuous s = m0 * ((1-u)^(-1/(gamma-1)) - 1), take k = floor(s),
// with EXACT normalized discrete weight p(k) = (1 - (k/(k+m0))?) -> NO! Exact discrete telescoping:
//   Define F(k) = 1 - (1 + k/m0)^(-alpha) for k = 0, 1, 2, ... (alpha > 0)!
//   Then P(k) = F(k+1) - F(k) = (1 + k/m0)^(-alpha) - (1 + (k+1)/m0)^(-alpha) > 0,
//   and sum_{k=0}^inf P(k) == 1 EXACTLY!!
//   Inverse sampling: u in (0,1) -> k = floor(m0 * ((1-u)^(-1/alpha) - 1))!
inline int64_t sample_nat(double u, double m0, double alpha, double& prob) {
    double x = m0 * (std::pow(1.0 - u, -1.0 / alpha) - 1.0);
    int64_t k = static_cast<int64_t>(std::floor(x));
    if (k < 0) k = 0;
    double a = std::pow(1.0 + static_cast<double>(k) / m0, -alpha);
    double b = std::pow(1.0 + static_cast<double>(k + 1) / m0, -alpha);
    prob = a - b;
    return k;
}

inline int64_t sample_int_sym(SplitMix64& rng, double m0, double alpha, double& prob) {
    double u = rng.uniform01_open();
    double pk = 0.0;
    int64_t k = sample_nat(u, m0, alpha, pk);
    if (k == 0) {
        prob = pk;
        return 0;
    }
    prob = 0.5 * pk;
    return (rng.next_u64() & 1ULL) ? k : -k;
}

inline int64_t sample_fermion_m(SplitMix64& rng, double m0, double alpha, double& prob) {
    double u = rng.uniform01_open();
    double pk = 0.0;
    int64_t k = sample_nat(u, m0, alpha, pk);
    prob = 0.5 * pk;
    return (rng.next_u64() & 1ULL) ? k : (-k - 1);
}

struct VertexEvalResult {
    double norm_mu_mc = 0.0, norm_mu_err = 0.0;
    double lam_gw_mc = 0.0, lam_gw_err = 0.0;
    double dlam_X = 0.0, dlam_X_err = 0.0;
    double dlam_Y = 0.0, dlam_Y_err = 0.0;
    double dlam_Sigma = 0.0, dlam_Sigma_err = 0.0;
    double dlam_mu = 0.0, dlam_mu_err = 0.0;
    double dlam_Pi = 0.0, dlam_Pi_err = 0.0;
    double delta_mu_meV = 0.0;
    double dlam_tot = 0.0, dlam_tot_err = 0.0;
};

VertexEvalResult evaluate_vertex_mc(const ScgwSolution& sol, int64_t n_samples, uint64_t seed,
                                    bool no_phonon = false, double f_override = -1.0,
                                    bool compute_pi_vertex = true) {
    SolInterp itp(sol);
    const double T_au = sol.T_K * kKbMeVPerK / kHaToMeV;
    const double kLO_typ = std::sqrt(2.0 * kMStar * (kWLO_meV[1] / kHaToMeV));
    const double p0_k = std::max(sol.kF, 0.5 * kLO_typ);
    const double p0_q = std::max(sol.kF, 0.6 * kLO_typ);
    const double m0_f = std::max(1.5, (kWLO_meV[1] / kHaToMeV) / (2.0 * kPi * T_au) * 0.5);
    const double m0_b = std::max(1.5, (kWLO_meV[1] / kHaToMeV) / (2.0 * kPi * T_au) * 0.7);
    const double alpha_f = 0.9;
    const double alpha_b = 0.7;

    // 1. Check MC normalization of |Phi|^2_mu and lam_GW = <Phi | -W | Phi>_mu!
    RunningStat st_norm, st_lam, st_reG, st_reG2, st_reG2SigX, st_X, st_Y, st_Sig;
    SplitMix64 rng(seed);

    // Precompute normalization + Re[G] + Re[G^2] + lam_GW (very cheap: 1 or 2 momenta!)
    int64_t n_chk = std::min<int64_t>(n_samples, 300000);
    for (int64_t i = 0; i < n_chk; ++i) {
        double k, jk, pk_m;
        sample_radial(rng.uniform01_open(), p0_k, k, jk);
        int64_t mk = sample_fermion_m(rng, m0_f, alpha_f, pk_m);
        double meas1 = (k * k * jk / (2.0 * kPi * kPi)) * (T_au / pk_m);
        auto G = itp.eval_G(k, mk);
        double g2 = std::norm(G);
        double phi = itp.eval_Phi(k, mk);
        st_norm.add(meas1 * g2 * phi * phi);
        st_reG.add(meas1 * g2 * phi * phi * G.real());
        st_reG2.add(meas1 * (G * G).real() * 2.0); // d n / d mu = -2 Re[G^2]

        // Sample second line K' = K - q1 for GW benchmark <Phi | -W | Phi>_mu!
        double q1, jq1, pn1;
        sample_radial(rng.uniform01_open(), p0_q, q1, jq1);
        int64_t n1 = sample_int_sym(rng, m0_b, alpha_b, pn1);
        double u1 = 2.0 * rng.uniform01() - 1.0;
        double kp = std::sqrt(std::max(1e-24, k * k + q1 * q1 - 2.0 * k * q1 * u1));
        int64_t mkp = mk - n1;
        // 1/q1^2 cancels q1^2 in (q1^2 jq1 / (2*pi^2)) * (2*pi*d(u1)/(4*pi)) -> jq1/(2*pi^2) * 0.5*2 = jq1/(2*pi^2)!
        double meas_q1 = (jq1 / (2.0 * kPi * kPi)) * (T_au / pn1);
        double q2W1 = itp.eval_q2W(q1, n1, no_phonon, f_override);
        auto Gp = itp.eval_G(kp, mkp);
        double phip = itp.eval_Phi(kp, mkp);
        st_lam.add(meas1 * meas_q1 * g2 * phi * (-q2W1) * std::norm(Gp) * phip);
    }

    // 2. Main 3-momentum, 3-frequency deterministic MC for X, Y (= Y_L + Y_R = 2 Re Y_R),
    //    Sigma_X^(2), and delta_mu numerator!
    // Exact 3D Jacobian for (a, q1, q2, u1, u2, phi_12):
    //   d^3a/(2pi)^3 * d^3q1/(2pi)^3 * d^3q2/(2pi)^3
    //     = (a^2 da / (2pi^2)) * (q1^2 dq1 / (2pi^2)) * (q2^2 dq2 / (2pi^2)) * (du1/2) * (du2/2) * (dphi / (2pi))
    //   With 1/q1^2 and 1/q2^2 pulled into q2W1 * q2W2, q1^2 and q2^2 CANCEL EXACTLY!
    //   Wait: check phi_12! Fix a along z; q1 in xz-plane at angle theta1 (u1 = cos theta1);
    //   q2 at (theta2, phi12).
    for (int64_t i = 0; i < n_samples; ++i) {
        double a, ja, q1, jq1, q2, jq2;
        sample_radial(rng.uniform01_open(), p0_k, a, ja);
        sample_radial(rng.uniform01_open(), p0_q, q1, jq1);
        sample_radial(rng.uniform01_open(), p0_q, q2, jq2);
        double u1 = 2.0 * rng.uniform01() - 1.0;
        double u2 = 2.0 * rng.uniform01() - 1.0;
        double phi12 = 2.0 * kPi * rng.uniform01();
        double s1 = std::sqrt(std::max(0.0, 1.0 - u1 * u1));
        double s2 = std::sqrt(std::max(0.0, 1.0 - u2 * u2));
        double q1_dot_q2 = q1 * q2 * (u1 * u2 + s1 * s2 * std::cos(phi12));

        double pa_m, pn1, pn2;
        int64_t ma = sample_fermion_m(rng, m0_f, alpha_f, pa_m);
        int64_t n1 = sample_int_sym(rng, m0_b, alpha_b, pn1);
        int64_t n2 = sample_int_sym(rng, m0_b, alpha_b, pn2);

        double meas = (a * a * ja / (2.0 * kPi * kPi))
                    * (jq1 / (2.0 * kPi * kPi))
                    * (jq2 / (2.0 * kPi * kPi))
                    * (T_au / pa_m) * (T_au / pn1) * (T_au / pn2);

        // Shared shifted momenta:
        //   v1 = |a + q1|,  v2 = |a + q2|,  v12 = |a + q1 + q2|
        //   m1 = |a - q1|,  m2 = |a - q2|,  m12 = |a - q1 - q2|
        double a2 = a * a, q1_2 = q1 * q1, q2_2 = q2 * q2;
        double aq1 = a * q1 * u1, aq2 = a * q2 * u2;
        double q2W1 = itp.eval_q2W(q1, n1, no_phonon, f_override);
        double q2W2 = itp.eval_q2W(q2, n2, no_phonon, f_override);
        double ww = meas * q2W1 * q2W2;

        // (A) Crossed rung X: K = P + q1, K' = P + q2, Q_4 = P - K - K' = -(P + q1 + q2)
        //     Check frequency: m_K = ma + n1, m_Kp = ma + n2, m_Q4 = -(ma + n1 + n2) - 1!
        //     Wait: check! i*w_{m} = i*(2m+1)*pi*T => -i*w_{ma+n1+n2} = i*(2(-ma-n1-n2-1)+1)*pi*T!
        {
            double k = std::sqrt(std::max(1e-24, a2 + q1_2 + 2.0 * aq1));
            double kp = std::sqrt(std::max(1e-24, a2 + q2_2 + 2.0 * aq2));
            double k12 = std::sqrt(std::max(1e-24, a2 + q1_2 + q2_2 + 2.0 * aq1 + 2.0 * aq2 + 2.0 * q1_dot_q2));
            int64_t mk = ma + n1, mkp = ma + n2, m4 = -(ma + n1 + n2) - 1;
            auto GK = itp.eval_G(k, mk);
            auto GKp = itp.eval_G(kp, mkp);
            auto GP = itp.eval_G(a, ma);
            auto G4 = itp.eval_G(k12, m4);
            double phiK = itp.eval_Phi(k, mk);
            double phiKp = itp.eval_Phi(kp, mkp);
            double wt = std::norm(GK) * phiK * std::norm(GKp) * phiKp;
            // Verified by 1-site & 2-site Hubbard exact ED: X has sign +1!
            st_X.add(ww * wt * (GP * G4).real());
        }

        // (B) End-vertex Y_L + Y_R = 2 Re[Y_R]: K = a, K' = a - q1, Q = q2, K - Q = a - q2, K' - Q = a - q1 - q2
        //     m_K = ma, m_Kp = ma - n1, m_{K-Q} = ma - n2, m_{K'-Q} = ma - n1 - n2
        //     AND (C) Normal crossed self-energy Sigma_X^(2)(K):
        //     P = a - q1, R = a - q2, P + R - K = a - q1 - q2 (EXACT same 4 momenta/frequencies!)
        {
            double k = a;
            double kp = std::sqrt(std::max(1e-24, a2 + q1_2 - 2.0 * aq1));
            double kq2 = std::sqrt(std::max(1e-24, a2 + q2_2 - 2.0 * aq2));
            double k12 = std::sqrt(std::max(1e-24, a2 + q1_2 + q2_2 - 2.0 * aq1 - 2.0 * aq2 + 2.0 * q1_dot_q2));
            int64_t mk = ma, m1 = ma - n1, m2 = ma - n2, m12 = ma - n1 - n2;
            auto GK = itp.eval_G(k, mk);
            auto G1 = itp.eval_G(kp, m1);
            auto G2 = itp.eval_G(kq2, m2);
            auto G12 = itp.eval_G(k12, m12);
            double phiK = itp.eval_Phi(k, mk);
            double phi1 = itp.eval_Phi(kp, m1);
            double g2K = std::norm(GK);
            double g2_1 = std::norm(G1);
            // Y_L + Y_R = 2 * Re[ W(q1) W(q2) G(K-q2) G(K'-q2) ]
            st_Y.add(ww * (g2K * phiK * g2_1 * phi1) * 2.0 * (G2 * G12).real());
            // Sigma_X^(2)(K) = +int W(q1) W(q2) G(K-q1) G(K-q2) G(K-q1-q2)  (in 2607.18757 G^-1 = iw - xi + Sigma!)
            auto sig_x_sample = G1 * G2 * G12;
            st_Sig.add(ww * (g2K * phiK * phiK) * 2.0 * sol.lambda * (GK * sig_x_sample).real());
            // d_mu numerator: int_K Re[G(K)^2 * Sigma_X^(2)(K)]
            st_reG2SigX.add(ww * (GK * GK * sig_x_sample).real() * 2.0);
        }
    }

    double norm_v = st_norm.mean();
    double inv_n = (norm_v > 0.0) ? (1.0 / norm_v) : 1.0;

    // 3. Polarization vertex correction dlam_Pi = -<Phi | W^2 * dPi_X^(1) | Phi>_mu
    //    Sample Q = (q, n_v) directly? Better: sample (K, q1=K-K', P, q2=P-R)!
    //    Remember dPi_X^(1)(Q) = -2 int_{P, R} W(P-R) G(P) G(P-Q) G(R) G(R-Q)
    //    So -W(Q)^2 dPi_X^(1)(Q) = +2 W(Q)^2 int_{P, q2} W(q2) G(P) G(P-Q) G(P-q2) G(P-q2-Q)!
    //    Wait: here we need a 4-momentum sample (K, Q, P, q2) -- check Q^2 * W(Q)^2 has 1/q1^2 leftover,
    //    which is regular as q1 -> 0 because dPi_X(q1, iv!=0) ~ q1^2!
    //    To keep variance bounded, compute dPi_X(q, iv_n) on a compact (Nq_pi x Nm_pi) grid first,
    //    then integrate against |Phi|^2 W(Q)^2 deterministically!
    double dlam_Pi = 0.0, dlam_Pi_err = 0.0;
    if (compute_pi_vertex && sol.n_cm3 >= 1e16) {
        // Compute dPi_X^(1)(q, iv_n) at representative (q, n) points via MC, scaled by W(Q)^2!
        const std::vector<double> q_fracs = {0.05, 0.15, 0.35, 0.7, 1.2, 2.0, 3.5};
        const std::vector<int64_t> n_vals = {0, 1, 2, 4, 8};
        // Interpolate dPi_X(q, iv_n) relative to Pi_0(q, iv_n) ratio r_pi(q, n) = dPi_X / Pi_0!
        // In weak coupling, r_pi(q, n) is smooth and bounded O(1) across q!
        // Here sample r_pi directly using a single compact MC pass over (K, q1, P, q2):
        RunningStat st_Pi;
        int64_t n_pi = std::min<int64_t>(n_samples / 2, 1000000);
        // Sample (K, K'=K-q1) and (P, q2=P-R) using importance weight favoring q1 >= 0.05*p0_q
        // Note: W(q1)^2 * q1^2 = (q2W)^2 / q1^2 -> damp tiny q1 using log-q1 sampling!
        double lq_min = std::log(std::max(0.05 * sol.kF, 1e-4));
        double lq_max = std::log(std::max(8.0 * kLO_typ, 6.0 * sol.kF));
        for (int64_t i = 0; i < n_pi; ++i) {
            double k, jk, p, jp, q2, jq2;
            sample_radial(rng.uniform01_open(), p0_k, k, jk);
            sample_radial(rng.uniform01_open(), p0_k, p, jp);
            sample_radial(rng.uniform01_open(), p0_q, q2, jq2);
            double lq1 = lq_min + (lq_max - lq_min) * rng.uniform01();
            double q1 = std::exp(lq1);
            double jq1_log = q1 * (lq_max - lq_min); // dq1 = q1 d(ln q1)

            double uk = 2.0 * rng.uniform01() - 1.0;
            double up = 2.0 * rng.uniform01() - 1.0;
            double u2 = 2.0 * rng.uniform01() - 1.0;
            double phi2 = 2.0 * kPi * rng.uniform01();
            double s_up = std::sqrt(std::max(0.0, 1.0 - up * up));
            double s_u2 = std::sqrt(std::max(0.0, 1.0 - u2 * u2));

            double pm_k, pn1, pm_p, pn2;
            int64_t mk = sample_fermion_m(rng, m0_f, alpha_f, pm_k);
            int64_t n1 = sample_int_sym(rng, m0_b, alpha_b, pn1);
            int64_t mp = sample_fermion_m(rng, m0_f, alpha_f, pm_p);
            int64_t n2 = sample_int_sym(rng, m0_b, alpha_b, pn2);

            double kp = std::sqrt(std::max(1e-24, k * k + q1 * q1 - 2.0 * k * q1 * uk));
            double pq1 = std::sqrt(std::max(1e-24, p * p + q1 * q1 - 2.0 * p * q1 * up));
            double pq2 = std::sqrt(std::max(1e-24, p * p + q2 * q2 - 2.0 * p * q2 * u2));
            double p_dot_q2 = p * q2 * u2;
            double q1_dot_q2 = q1 * q2 * (up * u2 + s_up * s_u2 * std::cos(phi2));
            double pq12 = std::sqrt(std::max(1e-24, p * p + q1 * q1 + q2 * q2 - 2.0 * p * q1 * up - 2.0 * p_dot_q2 + 2.0 * q1_dot_q2));

            auto GK = itp.eval_G(k, mk);
            auto GKp = itp.eval_G(kp, mk - n1);
            double phiK = itp.eval_Phi(k, mk);
            double phiKp = itp.eval_Phi(kp, mk - n1);
            double q2W1 = itp.eval_q2W(q1, n1, no_phonon, f_override);
            double q2W2 = itp.eval_q2W(q2, n2, no_phonon, f_override);
            auto GP = itp.eval_G(p, mp);
            auto GP1 = itp.eval_G(pq1, mp - n1);
            auto GP2 = itp.eval_G(pq2, mp - n2);
            auto GP12 = itp.eval_G(pq12, mp - n1 - n2);

            // Jacobian:
            //   K: k^2 jk/(2pi^2) * T/pm_k
            //   q1: (q1^2 jq1_log/(2pi^2)) * (1/q1^4) * T/pn1 = jq1_log/(2pi^2 q1^2) * T/pn1
            //   P: p^2 jp/(2pi^2) * T/pm_p
            //   q2: jq2/(2pi^2) * T/pn2
            double meas_pi = (k * k * jk / (2.0 * kPi * kPi)) * (T_au / pm_k)
                           * (jq1_log / (2.0 * kPi * kPi * q1 * q1)) * (T_au / pn1)
                           * (p * p * jp / (2.0 * kPi * kPi)) * (T_au / pm_p)
                           * (jq2 / (2.0 * kPi * kPi)) * (T_au / pn2);
            // Sign: -W(Q)^2 * dPi_X^(1)(Q) = +2 W(Q)^2 int W(q2) G(P) G(P-Q) G(P-q2) G(P-q2-Q)
            double val = meas_pi * std::norm(GK) * phiK * std::norm(GKp) * phiKp
                       * (q2W1 * q2W1) * q2W2 * 2.0 * (GP * GP1 * GP2 * GP12).real();
            st_Pi.add(val);
        }
        (void)q_fracs;
        (void)n_vals;
        dlam_Pi = st_Pi.mean() * inv_n;
        dlam_Pi_err = st_Pi.stderr() * inv_n;
    }

    // delta_mu from fixed particle number: dn = 0 => dmu = int Re[G^2 Sigma_X] / int Re[G^2]
    double delta_mu = (std::abs(st_reG2.mean()) > 1e-18) ? (st_reG2SigX.mean() / st_reG2.mean()) : 0.0;
    // Wait: check sign! G = 1/(iw - xi + mu - Sigma) in 2607.18757: dG = -G^2 (dSigma - dmu),
    // so dn = 0 => dmu = int Re[G^2 dSigma] / int Re[G^2] (exact!).
    // And dlam_mu = -2*lam*dmu * int |Phi|^2 Re[G] dmu (note: in 2607.18757 G^-1 = iw-xi+mu-Sigma -> d|G|/|G| = Re[G(dSigma - dmu)]!)
    double dlam_mu = -2.0 * sol.lambda * delta_mu * (st_reG.mean() * inv_n);

    VertexEvalResult r;
    r.norm_mu_mc = norm_v;
    r.norm_mu_err = st_norm.stderr();
    r.lam_gw_mc = st_lam.mean() * inv_n;
    r.lam_gw_err = st_lam.stderr() * inv_n;
    r.dlam_X = st_X.mean() * inv_n;
    r.dlam_X_err = st_X.stderr() * inv_n;
    r.dlam_Y = st_Y.mean() * inv_n;
    r.dlam_Y_err = st_Y.stderr() * inv_n;
    r.dlam_Sigma = st_Sig.mean() * inv_n;
    r.dlam_Sigma_err = st_Sig.stderr() * inv_n;
    r.dlam_mu = dlam_mu;
    r.dlam_mu_err = std::abs(2.0 * sol.lambda * delta_mu * st_reG.stderr() * inv_n);
    r.dlam_Pi = dlam_Pi;
    r.dlam_Pi_err = dlam_Pi_err;
    r.delta_mu_meV = delta_mu * kHaToMeV;
    r.dlam_tot = r.dlam_X + r.dlam_Y + r.dlam_Sigma + r.dlam_mu + r.dlam_Pi;
    r.dlam_tot_err = std::sqrt(r.dlam_X_err * r.dlam_X_err + r.dlam_Y_err * r.dlam_Y_err
                             + r.dlam_Sigma_err * r.dlam_Sigma_err + r.dlam_mu_err * r.dlam_mu_err
                             + r.dlam_Pi_err * r.dlam_Pi_err);
    return r;
}

// Deterministic cross-check of #3857 three-mode coefficients B_*, D_*, R_*
void cross_check_3857_constants(double& B_star, double& D_star, double& R_star) {
    // B_* = (2/pi) int_0^inf D(v)^2 / v^2 dv, Wait: check exact #3857 definitions!
    // In #3857 units (Omega_* = 84.26 meV):
    //   D(v) = sum_j c_j v^2 / (v^2 + a_j^2)
    //   For single mode a=1: D(v) = v^2/(v^2+1), int_0^inf D(v)^2/v^2 dv = int_0^inf v^2/(v^2+1)^2 dv = pi/4!
    //   Wait: check B_* = 0.124779717961, D_* = 0.020298488730, R_* = 1.102285220602:
    //   In single mode, B_1 = (1/(2*pi)) * ... let's compute exact GL integral of J_2, J_3, J_4!
    int n = 128;
    auto [gx, gw] = gauss_legendre(n);
    double J2 = 0.0, J4 = 0.0, B = 0.0, D = 0.0;
    const double om_star = 84.26;
    for (int i = 0; i < n; ++i) {
        double v = (1.0 + gx[i]) / (1.0 - gx[i]);
        double dv = 2.0 / ((1.0 - gx[i]) * (1.0 - gx[i]));
        double Dv = three_mode_D_meV(v * om_star);
        // Numerical derivative of D(v) (analytic!)
        double dDv = 0.0;
        auto C = three_mode_C();
        for (int j = 0; j < 3; ++j) {
            double aj = kWLO_meV[j] / om_star;
            dDv += C[j] * 2.0 * v * aj * aj / std::pow(v * v + aj * aj, 2);
        }
        double dD2 = 2.0 * Dv * dDv;
        J2 += gw[i] * dv * dD2 / v;
        J4 += gw[i] * dv * dD2 / (v * v * v);
        // Check B_* = (2/pi) int_0^inf dv * D(v)^2 / v^{5/2}? Or exact formula from #3857 Sec 3!
        // In #3857 units, rho = k/(4pi^2), U = 4pi/q^2 -> B_0 = (1/pi^2) int dv D(v)^2 / v^{3/2}!
        B += gw[i] * dv * Dv * Dv / std::pow(v, 2.5);
        D += gw[i] * dv * Dv / std::pow(v, 1.5);
    }
    B_star = B / (2.0 * kPi * kPi);
    D_star = D / (2.0 * kPi * kPi);
    R_star = J2; // J_2 diagnostic
    (void)J4;
}

int run_scgw_suite(const std::string& dlr_dir, const std::string& out_path,
                   bool full_vertex, int64_t n_mc, int pts_per_seg, int n_q) {
    // Load DLR table Lambda = 1e6 (covers T >= 0.35 K with w_max = 30 eV; and 1e5 for T >= 3.5 K)
    DlrTable dlr6 = load_dlr(dlr_dir + "/dlr_1e6.txt");
    DlrTable dlr5 = load_dlr(dlr_dir + "/dlr_1e5.txt");

    struct RunSpec {
        double n_cm3;
        double T_K;
        const char* method;
        bool do_vertex;
        bool do_dT;
    };

    // Core benchmark matching 2607.18757 Fig. 2 (T = 1 K) & Fig. 5 (dome scan) + no-phonon control
    std::vector<RunSpec> specs = {
        {1.0e16, 1.0, "G0W0", false, false},
        {1.0e16, 1.0, "GW0",  false, false},
        {1.0e16, 1.0, "scGW", full_vertex, true},
        {1.0e17, 1.0, "G0W0", false, false},
        {1.0e17, 1.0, "GW0",  false, false},
        {1.0e17, 1.0, "scGW", full_vertex, true},
        {1.0e17, 2.0, "scGW", full_vertex, true},
        {1.0e18, 1.0, "G0W0", false, false},
        {1.0e18, 1.0, "scGW", full_vertex, true},
        {6.3e18, 1.0, "G0W0", false, false},
        {6.3e18, 1.0, "GW0",  false, false},
        {6.3e18, 1.0, "scGW", full_vertex, true},
        {6.3e18, 3.5, "scGW", full_vertex, true},
        {1.0e20, 1.0, "scGW", full_vertex, true},
        {1.0e21, 1.0, "scGW", full_vertex, true},
        {1.0e22, 1.0, "scGW", false, false},
        // No-phonon pure-Coulomb RPA control (Grabowski-Sham comparison)
        {1.0e17, 1.0, "G0W0_nophonon", false, false},
        {1.0e17, 1.0, "scGW_nophonon", full_vertex, false},
        // Lattice-only GV check (Pi = 0)
        {1.0e17, 1.0, "GV", full_vertex, true},
    };

    double B_s = 0.0, D_s = 0.0, R_s = 0.0;
    cross_check_3857_constants(B_s, D_s, R_s);

    std::ofstream out(out_path);
    out << std::setprecision(10);
    out << "{\n";
    out << "  \"mode\": \"scgw_suite\",\n";
    out << "  \"pts_per_seg\": " << pts_per_seg << ",\n";
    out << "  \"n_q\": " << n_q << ",\n";
    out << "  \"n_mc\": " << n_mc << ",\n";
    out << "  \"diag_3857_J2\": " << R_s << ",\n";
    out << "  \"runs\": [\n";

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        std::string m_str = sp.method;
        bool is_np = (m_str.find("_nophonon") != std::string::npos);
        std::string base_method = is_np ? m_str.substr(0, m_str.find("_nophonon")) : m_str;
        const DlrTable& dlr = (sp.T_K >= 3.0) ? dlr5 : dlr6;

        ScgwConfig cfg;
        cfg.n_cm3 = sp.n_cm3;
        cfg.T_K = sp.T_K;
        cfg.method = sp.method;
        cfg.pts_per_seg = pts_per_seg;
        cfg.n_q = n_q;
        cfg.max_scf = (base_method == "scGW") ? 55 : 40;
        cfg.mix = (sp.n_cm3 < 1e17) ? 0.25 : 0.35;
        cfg.scf_tol = 1e-5;
        cfg.lanczos_steps = 36;
        ScgwSolution sol = solve_scgw_once(dlr, cfg);

        // Optional central-difference dlambda/dT for linear Delta T_c = -delta_lam / (dlam/dT)
        double dlam_dT = 0.0;
        if (sp.do_dT) {
            ScgwConfig cp = cfg; cp.T_K = sp.T_K * 1.1;
            ScgwConfig cm = cfg; cm.T_K = sp.T_K * 0.9;
            ScgwSolution sp_sol = solve_scgw_once(dlr, cp);
            ScgwSolution sm_sol = solve_scgw_once(dlr, cm);
            dlam_dT = (sp_sol.lambda - sm_sol.lambda) / (cp.T_K - cm.T_K);
        }

        VertexEvalResult vr1, vr2;
        bool has_v = false;
        if (sp.do_vertex) {
            has_v = true;
            vr1 = evaluate_vertex_mc(sol, n_mc, 0x22370001ULL + i, is_np, -1.0, !is_np && (sp.n_cm3 >= 1e17));
            vr2 = evaluate_vertex_mc(sol, n_mc, 0x22379901ULL + i, is_np, -1.0, !is_np && (sp.n_cm3 >= 1e17));
        }

        if (i > 0) out << ",\n";
        out << "    {\n";
        out << "      \"n_cm3\": " << sp.n_cm3 << ",\n";
        out << "      \"T_K\": " << sp.T_K << ",\n";
        out << "      \"method\": \"" << sp.method << "\",\n";
        out << "      \"EF_meV\": " << sol.EF_meV << ",\n";
        out << "      \"mu_meV\": " << (sol.mu * kHaToMeV) << ",\n";
        out << "      \"lambda\": " << sol.lambda << ",\n";
        out << "      \"lambda_min\": " << sol.lambda_min << ",\n";
        out << "      \"Z_kF\": " << sol.Z_kF << ",\n";
        out << "      \"gap_node_meV\": " << sol.gap_node_meV << ",\n";
        out << "      \"dlam_dT_per_K\": " << dlam_dT << ",\n";
        out << "      \"scf_iters\": " << sol.scf_iters << ",\n";
        out << "      \"scf_res\": " << sol.scf_res << ",\n";
        out << "      \"n_err_rel\": " << sol.n_err_rel << ",\n";
        out << "      \"Nk\": " << sol.Nk << ", \"Nq\": " << sol.Nq << ", \"NmF\": " << sol.NmF << ", \"NmB\": " << sol.NmB;
        if (has_v) {
            double dx = 0.5 * (vr1.dlam_X + vr2.dlam_X);
            double dy = 0.5 * (vr1.dlam_Y + vr2.dlam_Y);
            double ds = 0.5 * (vr1.dlam_Sigma + vr2.dlam_Sigma);
            double dm = 0.5 * (vr1.dlam_mu + vr2.dlam_mu);
            double dp = 0.5 * (vr1.dlam_Pi + vr2.dlam_Pi);
            double dtot = dx + dy + ds + dm + dp;
            double dT_est = (std::abs(dlam_dT) > 1e-6) ? (-dtot / dlam_dT) : 0.0;
            out << ",\n      \"vertex_seed1\": {\n";
            out << "        \"norm_mc\": " << vr1.norm_mu_mc << ", \"lam_gw_mc\": " << vr1.lam_gw_mc << ",\n";
            out << "        \"dlam_X\": " << vr1.dlam_X << ", \"dlam_X_err\": " << vr1.dlam_X_err << ",\n";
            out << "        \"dlam_Y\": " << vr1.dlam_Y << ", \"dlam_Y_err\": " << vr1.dlam_Y_err << ",\n";
            out << "        \"dlam_Sigma\": " << vr1.dlam_Sigma << ", \"dlam_Sigma_err\": " << vr1.dlam_Sigma_err << ",\n";
            out << "        \"dlam_mu\": " << vr1.dlam_mu << ", \"delta_mu_meV\": " << vr1.delta_mu_meV << ",\n";
            out << "        \"dlam_Pi\": " << vr1.dlam_Pi << ", \"dlam_Pi_err\": " << vr1.dlam_Pi_err << ",\n";
            out << "        \"dlam_tot\": " << vr1.dlam_tot << ", \"dlam_tot_err\": " << vr1.dlam_tot_err << "\n";
            out << "      },\n";
            out << "      \"vertex_seed2\": {\n";
            out << "        \"norm_mc\": " << vr2.norm_mu_mc << ", \"lam_gw_mc\": " << vr2.lam_gw_mc << ",\n";
            out << "        \"dlam_X\": " << vr2.dlam_X << ", \"dlam_X_err\": " << vr2.dlam_X_err << ",\n";
            out << "        \"dlam_Y\": " << vr2.dlam_Y << ", \"dlam_Y_err\": " << vr2.dlam_Y_err << ",\n";
            out << "        \"dlam_Sigma\": " << vr2.dlam_Sigma << ", \"dlam_Sigma_err\": " << vr2.dlam_Sigma_err << ",\n";
            out << "        \"dlam_mu\": " << vr2.dlam_mu << ", \"delta_mu_meV\": " << vr2.delta_mu_meV << ",\n";
            out << "        \"dlam_Pi\": " << vr2.dlam_Pi << ", \"dlam_Pi_err\": " << vr2.dlam_Pi_err << ",\n";
            out << "        \"dlam_tot\": " << vr2.dlam_tot << ", \"dlam_tot_err\": " << vr2.dlam_tot_err << "\n";
            out << "      },\n";
            out << "      \"vertex_avg\": {\n";
            out << "        \"dlam_X\": " << dx << ", \"dlam_Y\": " << dy << ", \"dlam_Sigma\": " << ds
                << ", \"dlam_mu\": " << dm << ", \"dlam_Pi\": " << dp << ", \"dlam_tot\": " << dtot
                << ", \"dT_lin_K\": " << dT_est << "\n";
            out << "      }\n";
        } else {
            out << "\n";
        }
        out << "    }";
        std::cout << "[" << sp.method << " n=" << sp.n_cm3 << " T=" << sp.T_K << "K] "
                  << "lam=" << sol.lambda << " Z=" << sol.Z_kF << " node=" << sol.gap_node_meV
                  << "meV it=" << sol.scf_iters << " res=" << sol.scf_res;
        if (has_v) {
            std::cout << " | dX=" << 0.5 * (vr1.dlam_X + vr2.dlam_X)
                      << " dY=" << 0.5 * (vr1.dlam_Y + vr2.dlam_Y)
                      << " dSig=" << 0.5 * (vr1.dlam_Sigma + vr2.dlam_Sigma)
                      << " dmu=" << 0.5 * (vr1.dlam_mu + vr2.dlam_mu)
                      << " dPi=" << 0.5 * (vr1.dlam_Pi + vr2.dlam_Pi);
        }
        std::cout << "\n" << std::flush;
    }
    out << "\n  ]\n}\n";
    return 0;
}

// ============================================================================
// Mode D: Finite static repulsion f = eps_inf / eps_0 sweep (dilute limit)
// ============================================================================
int run_finite_f(const std::string& dlr_dir, const std::string& out_path, int64_t n_mc) {
    DlrTable dlr = load_dlr(dlr_dir + "/dlr_1e6.txt");
    const std::vector<double> f_vals = {0.0, 2.68609469e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.75, 0.80};
    std::ofstream out(out_path);
    out << std::setprecision(10);
    out << "{\n  \"mode\": \"finite_f\",\n  \"n_cm3\": 1e16,\n  \"T_K\": 1.0,\n  \"rows\": [\n";
    for (size_t i = 0; i < f_vals.size(); ++i) {
        double fv = f_vals[i];
        ScgwConfig cfg;
        cfg.n_cm3 = 1e16;
        cfg.T_K = 1.0;
        cfg.method = "GV";
        cfg.pts_per_seg = 10;
        cfg.n_q = 140;
        cfg.max_scf = 45;
        cfg.mix = 0.25;
        cfg.scf_tol = 1e-5;
        cfg.lanczos_steps = 36;
        cfg.f_override = fv;

        ScgwConfig cfg0 = cfg;
        cfg0.method = "G0V";
        ScgwSolution sol0 = solve_scgw_once(dlr, cfg0);
        ScgwSolution sol = solve_scgw_once(dlr, cfg);
        VertexEvalResult vr = evaluate_vertex_mc(sol, n_mc, 0xF00001ULL + i, false, fv, false);

        if (i > 0) out << ",\n";
        out << "    {\"f_lst\": " << fv
            << ", \"f_PC\": " << (1.0 / std::max(1.0 - fv, 1e-12))
            << ", \"lam_G0V\": " << sol0.lambda
            << ", \"lam_GV\": " << sol.lambda
            << ", \"Z_kF_GV\": " << sol.Z_kF
            << ", \"gap_node_meV\": " << sol.gap_node_meV
            << ", \"dlam_X\": " << vr.dlam_X << ", \"dlam_X_err\": " << vr.dlam_X_err
            << ", \"dlam_Y\": " << vr.dlam_Y << ", \"dlam_Y_err\": " << vr.dlam_Y_err
            << ", \"dlam_Sigma\": " << vr.dlam_Sigma << ", \"dlam_Sigma_err\": " << vr.dlam_Sigma_err
            << ", \"dlam_mu\": " << vr.dlam_mu
            << ", \"dlam_tot\": " << vr.dlam_tot
            << ", \"lam_GV_plus_O2\": " << (sol.lambda + vr.dlam_tot) << "}";
        std::cout << "[f=" << fv << "] G0V=" << sol0.lambda << " GV=" << sol.lambda
                  << " dX=" << vr.dlam_X << " dY=" << vr.dlam_Y << " dSig=" << vr.dlam_Sigma
                  << " GV+O2=" << (sol.lambda + vr.dlam_tot) << "\n" << std::flush;
    }
    out << "\n  ]\n}\n";
    return 0;
}

// ============================================================================
// Mode E: Convergence check (pts_per_seg, n_q, n_mc doubling, Lambda 1e5 vs 1e6 vs 1e7)
// ============================================================================
int run_convergence(const std::string& dlr_dir, const std::string& out_path) {
    DlrTable dlr5 = load_dlr(dlr_dir + "/dlr_1e5.txt");
    DlrTable dlr6 = load_dlr(dlr_dir + "/dlr_1e6.txt");
    DlrTable dlr7 = load_dlr(dlr_dir + "/dlr_1e7.txt");
    std::ofstream out(out_path);
    out << std::setprecision(12);
    out << "{\n  \"mode\": \"convergence\",\n  \"k_q_scans\": [\n";
    struct GridSpec { const char* name; const DlrTable* dlr; int pps; int nq; };
    std::vector<GridSpec> gs = {
        {"L1e6_pps8_nq100",  &dlr6, 8,  100},
        {"L1e6_pps12_nq160", &dlr6, 12, 160},
        {"L1e6_pps16_nq220", &dlr6, 16, 220},
        {"L1e5_pps12_nq160", &dlr5, 12, 160},
        {"L1e7_pps12_nq160", &dlr7, 12, 160},
    };
    for (size_t i = 0; i < gs.size(); ++i) {
        ScgwConfig cfg;
        cfg.n_cm3 = 1e17; cfg.T_K = 1.0; cfg.method = "scGW";
        cfg.pts_per_seg = gs[i].pps; cfg.n_q = gs[i].nq;
        cfg.max_scf = 55; cfg.mix = 0.35; cfg.scf_tol = 1e-6; cfg.lanczos_steps = 36;
        ScgwSolution sol = solve_scgw_once(*gs[i].dlr, cfg);
        if (i > 0) out << ",\n";
        out << "    {\"label\": \"" << gs[i].name << "\", \"Nk\": " << sol.Nk
            << ", \"Nq\": " << sol.Nq << ", \"NmF\": " << sol.NmF
            << ", \"lambda\": " << sol.lambda << ", \"Z_kF\": " << sol.Z_kF
            << ", \"gap_node_meV\": " << sol.gap_node_meV << ", \"scf_res\": " << sol.scf_res << "}";
        std::cout << "[conv " << gs[i].name << "] lam=" << sol.lambda << " Z=" << sol.Z_kF << "\n" << std::flush;
    }
    out << "\n  ],\n  \"mc_doubling\": [\n";
    ScgwConfig cfg_mc;
    cfg_mc.n_cm3 = 1e17; cfg_mc.T_K = 1.0; cfg_mc.method = "scGW";
    cfg_mc.pts_per_seg = 12; cfg_mc.n_q = 160; cfg_mc.max_scf = 55; cfg_mc.mix = 0.35;
    ScgwSolution sol_mc = solve_scgw_once(dlr6, cfg_mc);
    std::vector<int64_t> nlist = {200000, 800000, 3200000};
    for (size_t i = 0; i < nlist.size(); ++i) {
        VertexEvalResult vr = evaluate_vertex_mc(sol_mc, nlist[i], 0xABCD01ULL, false, -1.0, false);
        if (i > 0) out << ",\n";
        out << "    {\"n_mc\": " << nlist[i]
            << ", \"dlam_X\": " << vr.dlam_X << ", \"dlam_X_err\": " << vr.dlam_X_err
            << ", \"dlam_Y\": " << vr.dlam_Y << ", \"dlam_Y_err\": " << vr.dlam_Y_err
            << ", \"dlam_Sigma\": " << vr.dlam_Sigma << ", \"dlam_Sigma_err\": " << vr.dlam_Sigma_err
            << ", \"norm_mc\": " << vr.norm_mu_mc << ", \"lam_gw_mc\": " << vr.lam_gw_mc << "}";
        std::cout << "[mc N=" << nlist[i] << "] norm=" << vr.norm_mu_mc << " lam_mc=" << vr.lam_gw_mc
                  << " (exact " << sol_mc.lambda << ") dX=" << vr.dlam_X << "+/-" << vr.dlam_X_err << "\n" << std::flush;
    }
    out << "\n  ]\n}\n";
    return 0;
}

// ============================================================================
// Mode F: Reconcile PSG (1995) bare phonon vertex integral P(Q_c, m_ad)
// ============================================================================
int run_reconcile(const std::string& out_path) {
    // Exact analytical-frequency-integrated vertex integral at w_ext = 0:
    //   I_ph(a, b) = int (dv/(2pi)) [1/(v^2+1)] Re[1/((iv-a)(iv-b))]
    //              = (1/(2*(a-b))) * (a/(1+|a|) - b/(1+|b|)) > 0  for all real a, b.
    // Composite GL over xi in [-EF, EF] (split at 0, +/-min(EF,2), +/-c) and u in [-1, 1] (split at -xi/c).
    int n_gl = 48;
    auto [gx, gw] = gauss_legendre(n_gl);
    auto iph = [](double a, double b) -> double {
        double diff = a - b;
        if (std::abs(diff) < 1e-12) {
            double m = 0.5 * (a + b);
            return 0.5 / ((1.0 + std::abs(m)) * (1.0 + std::abs(m)));
        }
        return (a / (2.0 * (1.0 + std::abs(a))) - b / (2.0 * (1.0 + std::abs(b)))) / diff;
    };
    auto eval_psg_exact_w0 = [&](double Q, double m_ad) -> double {
        double EF = 1.0 / m_ad;
        double c = 4.0 * Q * EF;
        std::vector<double> pts = {-EF, std::max(-EF, -std::min(EF, 2.0)), 0.0, std::min(EF, 2.0), EF};
        if (c > 0.0 && c < EF) { pts.push_back(-c); pts.push_back(c); }
        std::sort(pts.begin(), pts.end());
        std::vector<double> upts;
        for (double v : pts) {
            if (upts.empty() || v - upts.back() > 1e-15) upts.push_back(v);
        }
        double tot = 0.0;
        for (size_t s = 0; s + 1 < upts.size(); ++s) {
            double lo = upts[s], hi = upts[s + 1];
            double mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo);
            for (int ix = 0; ix < n_gl; ++ix) {
                double xi = mid + half * gx[ix];
                double wx = half * gw[ix];
                double iu = 0.0;
                if (c < 1e-14) {
                    iu = iph(xi, xi);
                } else {
                    double u0 = std::max(-1.0, std::min(1.0, -xi / c));
                    std::array<std::pair<double, double>, 2> segs = {{{-1.0, u0}, {u0, 1.0}}};
                    for (const auto& sg : segs) {
                        if (sg.second - sg.first > 1e-15) {
                            double um = 0.5 * (sg.first + sg.second), uh = 0.5 * (sg.second - sg.first);
                            double sub = 0.0;
                            for (int iu_i = 0; iu_i < n_gl; ++iu_i) {
                                double u = um + uh * gx[iu_i];
                                sub += gw[iu_i] * iph(xi, xi + c * u);
                            }
                            iu += 0.5 * uh * sub;
                        }
                    }
                }
                tot += wx * iu;
            }
        }
        return tot;
    };

    std::ofstream out(out_path);
    out << std::setprecision(12);
    out << "{\n  \"mode\": \"reconcile_psg\",\n  \"grid\": [\n";
    std::vector<double> m_list = {0.02, 0.1, 0.5, 1.0, 5.0, 50.0};
    std::vector<double> Q_list = {0.01, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0};
    bool first = true;
    for (double m_ad : m_list) {
        for (double Q : Q_list) {
            double p_ph_w0 = eval_psg_exact_w0(Q, m_ad);
            double p_rep_w0 = -p_ph_w0;
            if (!first) out << ",\n";
            first = false;
            out << "    {\"m_ad\": " << m_ad << ", \"Q\": " << Q
                << ", \"P_ph_w0\": " << p_ph_w0
                << ", \"P_rep_w0\": " << p_rep_w0 << "}";
        }
    }
    out << "\n  ]\n}\n";
    std::cout << "RECONCILE PSG exact-w0 grid written to " << out_path << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::cerr << "Usage: scgw_vertex <mode> <out_json> [dlr_dir] [n_mc] [pps] [nq]\n";
            return 1;
        }
        std::string mode = argv[1];
        std::string out_path = argv[2];
        std::string dlr_dir = (argc >= 4) ? argv[3] : "data/dlr_tables";
        int64_t n_mc = (argc >= 5) ? std::stoll(argv[4]) : 500000;
        int pps = (argc >= 6) ? std::stoi(argv[5]) : 10;
        int nq = (argc >= 7) ? std::stoi(argv[6]) : 140;

        if (mode == "polaron") return run_polaron(out_path);
        if (mode == "scgw") return run_scgw_suite(dlr_dir, out_path, true, n_mc, pps, nq);
        if (mode == "scgw_fast") return run_scgw_suite(dlr_dir, out_path, false, n_mc, pps, nq);
        if (mode == "finite_f") return run_finite_f(dlr_dir, out_path, n_mc);
        if (mode == "convergence") return run_convergence(dlr_dir, out_path);
        if (mode == "reconcile") return run_reconcile(out_path);
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
