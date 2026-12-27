/*
 * Standard Textbook Sequential Single-Spin Metropolis + Over-Relaxation SA-MC (Coloring-Free)
 *
 * Implements unmodified, general-graph atomistic spin Monte Carlo following:
 *   - N. Metropolis et al., J. Chem. Phys. 21, 1087 (1953)
 *   - S. Kirkpatrick, C. D. Gelatt, and M. P. Vecchi, Science 220, 671 (1983)
 *   - M. Creutz, Phys. Rev. D 36, 515 (1987) (microcanonical over-relaxation)
 *   - D. Hinzke and U. Nowak, Comput. Phys. Commun. 121-122, 334 (1999) (adaptive cone move)
 *   - S. Buhrandt and L. Fritz, Phys. Rev. B 88, 195137 (2013)
 *
 * Operates on ANY arbitrary anisotropic bilinear spin-tensor CSR graph without lattice coloring.
 * Parallelizes strictly across independent trajectories K via OpenMP; within each trajectory,
 * spins are updated sequentially with exact detailed balance.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <omp.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* xoshiro256** per-trajectory PRNG (Blackman & Vigna 2021) */
typedef struct {
    uint64_t s[4];
} rng_state_t;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(rng_state_t *st, uint64_t seed) {
    uint64_t x = seed;
    st->s[0] = splitmix64(&x);
    st->s[1] = splitmix64(&x);
    st->s[2] = splitmix64(&x);
    st->s[3] = splitmix64(&x);
}

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_u64(rng_state_t *st) {
    const uint64_t result = rotl64(st->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = st->s[1] << 17;
    st->s[2] ^= st->s[0];
    st->s[3] ^= st->s[1];
    st->s[1] ^= st->s[2];
    st->s[0] ^= st->s[3];
    st->s[2] ^= t;
    st->s[3] = rotl64(st->s[3], 45);
    return result;
}

static inline double rng_uniform(rng_state_t *st) {
    return (double)(rng_u64(st) >> 11) * (1.0 / 9007199254740992.0);
}

static inline void rng_gauss2(rng_state_t *st, double *g0, double *g1) {
    double u1 = rng_uniform(st);
    if (u1 < 1e-15) u1 = 1e-15;
    double u2 = rng_uniform(st);
    double r = sqrt(-2.0 * log(u1));
    double phi = 2.0 * M_PI * u2;
    *g0 = r * cos(phi);
    *g1 = r * sin(phi);
}

/* Compute exchange + Zeeman effective field h_ex(i) = B_i - sum_{j in N(i)} J_dir_{i<-j} S_j */
static inline void compute_h_ex(
    int i,
    const int64_t *row_ptr,
    const int32_t *col_idx,
    const double *J_dir,
    const double *B,
    const double *S,
    double *hx,
    double *hy,
    double *hz
) {
    double fx = B[3 * i + 0];
    double fy = B[3 * i + 1];
    double fz = B[3 * i + 2];
    int64_t start = row_ptr[i];
    int64_t end = row_ptr[i + 1];
    for (int64_t e = start; e < end; ++e) {
        int32_t j = col_idx[e];
        const double *Sj = S + 3 * (int64_t)j;
        const double *Je = J_dir + 9 * e;
        double sx = Sj[0], sy = Sj[1], sz = Sj[2];
        fx -= Je[0] * sx + Je[1] * sy + Je[2] * sz;
        fy -= Je[3] * sx + Je[4] * sy + Je[5] * sz;
        fz -= Je[6] * sx + Je[7] * sy + Je[8] * sz;
    }
    *hx = fx;
    *hy = fy;
    *hz = fz;
}

/* Compute exact single-site anisotropy energy -S_i^T K_i S_i */
static inline double site_aniso_energy(const double *Ki, double sx, double sy, double sz) {
    double kx = Ki[0] * sx + Ki[1] * sy + Ki[2] * sz;
    double ky = Ki[3] * sx + Ki[4] * sy + Ki[5] * sz;
    double kz = Ki[6] * sx + Ki[7] * sy + Ki[8] * sz;
    return -(sx * kx + sy * ky + sz * kz);
}

/* Exact total Hamiltonian energy per site for verification against PyTorch */
double total_energy_per_site_c(
    int N,
    const int64_t *row_ptr,
    const int32_t *col_idx,
    const double *J_dir,
    const double *K_mat,
    const double *B,
    const double *S
) {
    double e_pair = 0.0;
    double e_aniso = 0.0;
    double e_zee = 0.0;
    for (int i = 0; i < N; ++i) {
        double sx = S[3 * i + 0], sy = S[3 * i + 1], sz = S[3 * i + 2];
        e_zee -= B[3 * i + 0] * sx + B[3 * i + 1] * sy + B[3 * i + 2] * sz;
        e_aniso += site_aniso_energy(K_mat + 9 * (int64_t)i, sx, sy, sz);
        int64_t start = row_ptr[i];
        int64_t end = row_ptr[i + 1];
        double acc = 0.0;
        for (int64_t e = start; e < end; ++e) {
            int32_t j = col_idx[e];
            const double *Sj = S + 3 * (int64_t)j;
            const double *Je = J_dir + 9 * e;
            double jx = Je[0] * Sj[0] + Je[1] * Sj[1] + Je[2] * Sj[2];
            double jy = Je[3] * Sj[0] + Je[4] * Sj[1] + Je[5] * Sj[2];
            double jz = Je[6] * Sj[0] + Je[7] * Sj[1] + Je[8] * Sj[2];
            acc += sx * jx + sy * jy + sz * jz;
        }
        e_pair += 0.5 * acc;
    }
    return (e_pair + e_aniso + e_zee) / (double)N;
}

/*
 * Standard sequential single-spin SA-MC + Over-Relaxation over K trajectories.
 * S_all: (K, N, 3) float64 array modified in-place.
 * Returns number of completed sweeps (allows optional wall-clock cap check).
 */
int run_standard_samc_or(
    int K,
    int N,
    const int64_t *row_ptr,
    const int32_t *col_idx,
    const double *J_dir,
    const double *K_mat,
    const double *B,
    double *S_all,
    int n_sweeps,
    int n_or_per_sweep,
    double T_start,
    double T_end,
    uint64_t base_seed,
    double wall_budget_s
) {
    const double log_T0 = log(T_start);
    const double log_T1 = log(T_end);
    const double t_begin = omp_get_wtime();
    volatile int timed_out = 0;
    int min_completed = n_sweeps;

    #pragma omp parallel for schedule(static) reduction(min:min_completed)
    for (int k = 0; k < K; ++k) {
        double *S = S_all + (int64_t)k * (int64_t)N * 3;
        rng_state_t rng;
        rng_seed(&rng, base_seed + 1000003ULL * (uint64_t)(k + 1));

        int done_swp = 0;
        for (int swp = 0; swp < n_sweeps; ++swp) {
            if (wall_budget_s > 0.0 && (swp % 5 == 0)) {
                if (omp_get_wtime() - t_begin > wall_budget_s) {
                    timed_out = 1;
                    break;
                }
            }
            if (timed_out) break;

            double frac = (n_sweeps > 1) ? ((double)swp / (double)(n_sweeps - 1)) : 1.0;
            double T = exp(log_T0 + frac * (log_T1 - log_T0));
            double inv_T = 1.0 / T;
            /* Temperature-adaptive Hinzke-Nowak Gaussian cone width */
            double sigma = 0.08 + 1.8 * sqrt(T / T_start);

            /* 1) Sequential single-spin Metropolis sweep over all N sites */
            for (int i = 0; i < N; ++i) {
                double hx, hy, hz;
                compute_h_ex(i, row_ptr, col_idx, J_dir, B, S, &hx, &hy, &hz);

                double sx = S[3 * i + 0], sy = S[3 * i + 1], sz = S[3 * i + 2];
                double g0, g1, g2, g3;
                rng_gauss2(&rng, &g0, &g1);
                rng_gauss2(&rng, &g2, &g3);

                double px = sx + sigma * g0;
                double py = sy + sigma * g1;
                double pz = sz + sigma * g2;
                double pn = sqrt(px * px + py * py + pz * pz);
                if (pn < 1e-12) continue;
                double inv_pn = 1.0 / pn;
                px *= inv_pn;
                py *= inv_pn;
                pz *= inv_pn;

                const double *Ki = K_mat + 9 * (int64_t)i;
                double e_old = -(sx * hx + sy * hy + sz * hz) + site_aniso_energy(Ki, sx, sy, sz);
                double e_new = -(px * hx + py * hy + pz * hz) + site_aniso_energy(Ki, px, py, pz);
                double dE = e_new - e_old;
                if (dE <= 0.0 || rng_uniform(&rng) < exp(-dE * inv_T)) {
                    S[3 * i + 0] = px;
                    S[3 * i + 1] = py;
                    S[3 * i + 2] = pz;
                }
            }

            /* 2) Sequential microcanonical over-relaxation sweeps with exact anisotropy check */
            for (int r = 0; r < n_or_per_sweep; ++r) {
                for (int i = 0; i < N; ++i) {
                    double hx, hy, hz;
                    compute_h_ex(i, row_ptr, col_idx, J_dir, B, S, &hx, &hy, &hz);
                    double h2 = hx * hx + hy * hy + hz * hz;
                    if (h2 <= 1e-24) continue;

                    double sx = S[3 * i + 0], sy = S[3 * i + 1], sz = S[3 * i + 2];
                    double proj = 2.0 * (sx * hx + sy * hy + sz * hz) / h2;
                    double rx = proj * hx - sx;
                    double ry = proj * hy - sy;
                    double rz = proj * hz - sz;
                    double rn = sqrt(rx * rx + ry * ry + rz * rz);
                    if (rn < 1e-12) continue;
                    double inv_rn = 1.0 / rn;
                    rx *= inv_rn;
                    ry *= inv_rn;
                    rz *= inv_rn;

                    const double *Ki = K_mat + 9 * (int64_t)i;
                    double dE_aniso = site_aniso_energy(Ki, rx, ry, rz) - site_aniso_energy(Ki, sx, sy, sz);
                    if (dE_aniso <= 0.0 || rng_uniform(&rng) < exp(-dE_aniso * inv_T)) {
                        S[3 * i + 0] = rx;
                        S[3 * i + 1] = ry;
                        S[3 * i + 2] = rz;
                    }
                }
            }
            done_swp = swp + 1;
        }
        if (done_swp < min_completed) min_completed = done_swp;
    }
    return min_completed;
}

/* Single-trajectory uninterrupted SA-MC+OR identical to k=0 of run_standard_samc_or,
 * recording exact per-site energy every hist_stride sweeps into hist_out (length 1 + n_sweeps/hist_stride). */
int run_standard_samc_or_hist(
    int N,
    const int64_t *row_ptr,
    const int32_t *col_idx,
    const double *J_dir,
    const double *K_mat,
    const double *B,
    double *S,
    int n_sweeps,
    int n_or_per_sweep,
    double T_start,
    double T_end,
    uint64_t base_seed,
    int hist_stride,
    double *hist_out
) {
    const double log_T0 = log(T_start);
    const double log_T1 = log(T_end);
    rng_state_t rng;
    rng_seed(&rng, base_seed + 1000003ULL);

    int h_idx = 0;
    hist_out[h_idx++] = total_energy_per_site_c(N, row_ptr, col_idx, J_dir, K_mat, B, S);

    for (int swp = 0; swp < n_sweeps; ++swp) {
        double frac = (n_sweeps > 1) ? ((double)swp / (double)(n_sweeps - 1)) : 1.0;
        double T = exp(log_T0 + frac * (log_T1 - log_T0));
        double inv_T = 1.0 / T;
        double sigma = 0.08 + 1.8 * sqrt(T / T_start);

        for (int i = 0; i < N; ++i) {
            double hx, hy, hz;
            compute_h_ex(i, row_ptr, col_idx, J_dir, B, S, &hx, &hy, &hz);

            double sx = S[3 * i + 0], sy = S[3 * i + 1], sz = S[3 * i + 2];
            double g0, g1, g2, g3;
            rng_gauss2(&rng, &g0, &g1);
            rng_gauss2(&rng, &g2, &g3);

            double px = sx + sigma * g0;
            double py = sy + sigma * g1;
            double pz = sz + sigma * g2;
            double pn = sqrt(px * px + py * py + pz * pz);
            if (pn < 1e-12) continue;
            double inv_pn = 1.0 / pn;
            px *= inv_pn;
            py *= inv_pn;
            pz *= inv_pn;

            const double *Ki = K_mat + 9 * (int64_t)i;
            double e_old = -(sx * hx + sy * hy + sz * hz) + site_aniso_energy(Ki, sx, sy, sz);
            double e_new = -(px * hx + py * hy + pz * hz) + site_aniso_energy(Ki, px, py, pz);
            double dE = e_new - e_old;
            if (dE <= 0.0 || rng_uniform(&rng) < exp(-dE * inv_T)) {
                S[3 * i + 0] = px;
                S[3 * i + 1] = py;
                S[3 * i + 2] = pz;
            }
        }

        for (int r = 0; r < n_or_per_sweep; ++r) {
            for (int i = 0; i < N; ++i) {
                double hx, hy, hz;
                compute_h_ex(i, row_ptr, col_idx, J_dir, B, S, &hx, &hy, &hz);
                double h2 = hx * hx + hy * hy + hz * hz;
                if (h2 <= 1e-24) continue;

                double sx = S[3 * i + 0], sy = S[3 * i + 1], sz = S[3 * i + 2];
                double proj = 2.0 * (sx * hx + sy * hy + sz * hz) / h2;
                double rx = proj * hx - sx;
                double ry = proj * hy - sy;
                double rz = proj * hz - sz;
                double rn = sqrt(rx * rx + ry * ry + rz * rz);
                if (rn < 1e-12) continue;
                double inv_rn = 1.0 / rn;
                rx *= inv_rn;
                ry *= inv_rn;
                rz *= inv_rn;

                const double *Ki = K_mat + 9 * (int64_t)i;
                double dE_aniso = site_aniso_energy(Ki, rx, ry, rz) - site_aniso_energy(Ki, sx, sy, sz);
                if (dE_aniso <= 0.0 || rng_uniform(&rng) < exp(-dE_aniso * inv_T)) {
                    S[3 * i + 0] = rx;
                    S[3 * i + 1] = ry;
                    S[3 * i + 2] = rz;
                }
            }
        }

        if (((swp + 1) % hist_stride) == 0) {
            hist_out[h_idx++] = total_energy_per_site_c(N, row_ptr, col_idx, J_dir, K_mat, B, S);
        }
    }
    return h_idx;
}
