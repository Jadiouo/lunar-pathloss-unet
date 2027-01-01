/* Inner loops of meshleak.py. POST-COMPETITION research, not part of the entry.
   Build: gcc -O2 -ffp-contract=off -shared -fPIC leakstep.c -o leakstep.so -lm */
#include <math.h>
#include <stdint.h>

/* Handle one hit for each of the m live rays. a[] maps live rays to original rays. Triangles p < n0 are terrain,
   p >= n0 the receiving surface. Returns the number of rays still alive. */
long step(long m, const float *t, const uint32_t *pr, const float *uv, int64_t *a, float *ray, float *s, int16_t *c,
          const double *W, const float *V, const int32_t *F, const float *N, long n0, double *R, float eps, int cmax) {
  long k = 0;
  for (long i = 0; i < m; i++) {
    if (!isfinite(t[i])) continue;
    long q = a[i], p = pr[i];
    float u = uv[2 * i], v = uv[2 * i + 1], w0 = 1.0f - u - v, X[3];
    const int32_t *f = F + 3 * p;
    const float *n = N + 3 * p;
    const float *A = V + 3 * (long)f[0], *B = V + 3 * (long)f[1], *C = V + 3 * (long)f[2];
    for (int d = 0; d < 3; d++) X[d] = A[d] * w0 + B[d] * u + C[d] * v;
    const float *D = ray + 6 * i + 3;
    float dn = n[0] * D[0] + n[1] * D[1] + n[2] * D[2];
    if (p >= n0) { /* receiving surface: count the ray */
      double *r = R + 4 * (p - n0), wq = W[q];
      if (c[q] == 0) r[0] += wq;
      r[1] += wq;
      r[2] += wq * pow(10.0, (double)s[q]);
      r[3] += wq * (double)s[q];
    } else { /* terrain: pass straight through, remember the angle */
      float g = fabsf(dn);
      if (g < 1e-3f) g = 1e-3f;
      if (g > 1.f) g = 1.f;
      s[q] += log10f(g);
      c[q]++;
    }
    if (c[q] > cmax) continue;
    /* Mitsuba's origin shift: (1 + max|p|) * eps along the normal, towards the ray direction */
    float mx = fabsf(X[0]);
    if (fabsf(X[1]) > mx) mx = fabsf(X[1]);
    if (fabsf(X[2]) > mx) mx = fabsf(X[2]);
    float mag = (dn > 0) - (dn < 0);
    mag = mag * (1 + mx) * eps;
    float D0 = D[0], D1 = D[1], D2 = D[2], *o = ray + 6 * k;
    o[0] = X[0] + mag * n[0]; o[1] = X[1] + mag * n[1]; o[2] = X[2] + mag * n[2];
    o[3] = D0; o[4] = D1; o[5] = D2;
    a[k++] = q;
  }
  return k;
}

/* Sampling density: walk along the unshifted ray and add iw (= K / solid angle) for every receiving triangle hit. */
long rhostep(long m, const float *t, const uint32_t *pr, int64_t *a, float *ray, const double *iw, double *rho) {
  long k = 0;
  for (long i = 0; i < m; i++) {
    if (!isfinite(t[i])) continue;
    long q = a[i];
    rho[q] += iw[pr[i]];
    float *r = ray + 6 * i, *o = ray + 6 * k, h = t[i] + 1e-3f, x[6];
    for (int d = 0; d < 3; d++) { x[d] = r[d] + h * r[3 + d]; x[3 + d] = r[3 + d]; }
    for (int d = 0; d < 6; d++) o[d] = x[d];
    a[k++] = q;
  }
  return k;
}
