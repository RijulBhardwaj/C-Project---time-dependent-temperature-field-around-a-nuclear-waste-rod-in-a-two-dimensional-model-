/* Time dependent temperature field around a nuclear waste rod in a
   two-dimensional (radially symmetric) model.

   PDE (r in the plane, u = temperature rise):
       u_t = xk * (u_rr + u_r / r) + Q(r,t),   Q = q0 * exp(-t/tc) for r < ra, else 0
       q0  = xk * t0 / ra^2
   u(r,0) = 0, u(rb,t) = 0, symmetry at r = 0.
   Scheme: Crank-Nicolson in time, central differences in r on the nodes
   r_j = (j+1)*h, h = rb/(n+1); the tridiagonal system is solved by LU.

   The program prints the profile (r, u) at the final time.
   All defaults reproduce the original program; see usage() for options. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void usage(const char *prog)
{
  fprintf(stderr,
    "usage: %s [-k xk] [-ra ra] [-rb rb] [-n n] [-t0 t0] [-tc tc] [-dt ht] [-m m]\n"
    "  -k  xk  thermal diffusivity            (default 3153.6)\n"
    "  -ra ra  rod (source) radius            (default 25)\n"
    "  -rb rb  outer boundary radius, u=0     (default 100)\n"
    "  -n  n   number of interior grid nodes  (default 19)\n"
    "  -t0 t0  source temperature scale       (default 10)\n"
    "  -tc tc  e-folding decay time of source (default 1)\n"
    "  -dt ht  time step                      (default 0.001)\n"
    "  -m  m   number of time levels, t_end = (m-1)*ht (default 2001)\n"
    "  -fix f  1 = corrected implicit matrix (sub-diagonal c[j], r=0 ghost term);\n"
    "          0 = original behaviour, kept as default (default 0)\n",
    prog);
}

int main(int argc, char **argv)
{
  int i, j, m = 2001, n = 19, k, fix = 0, lag;
  double ht = 1.0 / (1001 - 1), tc = 1, xk = 3153.6, ra = 25, rb = 100, t0 = 10;
  double h, h2, s0, cs, a0, b0, c0, r, t;
  double *a, *b, *c, *y, *g, *w, *v, *u, *xp, *xc, *sp, *sc, *tmp;

  for (k = 1; k < argc; ++k)
    {
    char *opt = argv[k];
    char *val = (k + 1 < argc) ? argv[k + 1] : NULL;
    if (val == NULL || strcmp(opt, "-h") == 0)
      { usage(argv[0]); return 1; }
    if      (strcmp(opt, "-k")  == 0) xk = atof(val);
    else if (strcmp(opt, "-ra") == 0) ra = atof(val);
    else if (strcmp(opt, "-rb") == 0) rb = atof(val);
    else if (strcmp(opt, "-n")  == 0) n  = atoi(val);
    else if (strcmp(opt, "-t0") == 0) t0 = atof(val);
    else if (strcmp(opt, "-tc") == 0) tc = atof(val);
    else if (strcmp(opt, "-dt") == 0) ht = atof(val);
    else if (strcmp(opt, "-m")  == 0) m  = atoi(val);
    else if (strcmp(opt, "-fix") == 0) fix = atoi(val);
    else { usage(argv[0]); return 1; }
    ++k;
    }
  if (n < 1 || m < 1 || ra <= 0 || rb <= 0 || xk <= 0 || tc <= 0 || ht <= 0)
    { usage(argv[0]); return 1; }

  h  = rb/(n+1);
  h2 = h*h;
  s0 = ht*xk*t0/(ra*ra);
  cs = ht*xk/h2;

  a  = malloc(n*sizeof *a);  b  = malloc(n*sizeof *b);
  c  = malloc(n*sizeof *c);  y  = malloc(n*sizeof *y);
  g  = malloc(n*sizeof *g);  w  = malloc(n*sizeof *w);
  v  = malloc(n*sizeof *v);  u  = malloc(n*sizeof *u);
  xp = calloc(n+1, sizeof *xp);  xc = calloc(n+1, sizeof *xc);
  sp = malloc(n*sizeof *sp);     sc = malloc(n*sizeof *sc);
  if (!a || !b || !c || !y || !g || !w || !v || !u || !xp || !xc || !sp || !sc)
    { fprintf(stderr, "out of memory\n"); return 1; }

  for (i = 0; i < n; ++i)
    {
    r = h*(i+1);
    a[i] =  2*(1+cs)*r;
    b[i] = -(1+0.5/(i+1))*cs*r;
    c[i] = -(1-0.5/(i+1))*cs*r;
    sp[i] = (r < ra) ? s0*r : 0;     /* source at t = 0 */
    }

  /* The original code multiplies row j by c[j-1] (lag = 1) and leaves the
     r=0 ghost value out of row 0; -fix 1 uses c[j] (lag = 0) and includes it. */
  lag = fix ? 0 : 1;
  if (fix)
    {
    a[0] += 4*c[0]/3;
    b[0] -= c[0]/3;
    }
  /* Find the elements in L and U (the matrix does not change in time) */
  w[0] = a[0];
  v[0] = c[0];
  u[0] = b[0]/w[0];
  for (j = 1; j < n; ++j)
    {
    v[j] = c[j];
    w[j] = a[j]-v[j-lag]*u[j-1];
    u[j] = b[j]/w[j];
    }

  for (i = 1; i < m; ++i)
    {
    t = ht*i;
    /* Assign the source of the radiation heat */
    for (j = 0; j < n; ++j)
      {
      r = h*(j+1);
      sc[j] = (r < ra) ? r*s0/exp(t/tc) : 0;
      }
    /* Find the values from the last time step */
    a0 = 2*(1-cs)*h;
    b0 = (1+0.5)*cs*h;
    c0 = (1-0.5)*cs*h;
    g[0] = a0*xp[0]+b0*xp[1]
      +c0*(4*xp[0]-xp[1])/3+sp[0]+sc[0];
    for (j = 1; j < n; ++j)
      {
      r = h*(j+1);
      a0 = 2*(1-cs)*r;
      b0 = (1+0.5/(j+1))*cs*r;
      c0 = (1-0.5/(j+1))*cs*r;
      g[j] = a0*xp[j]+b0*xp[j+1]+c0*xp[j-1]+sp[j]+sc[j];
      }
    /* Find the solution of the temperature */
    y[0] = g[0]/w[0];
    for (j = 1; j < n; ++j)
      y[j] = (g[j]-v[j-lag]*y[j-1])/w[j];
    xc[n] = 0;
    xc[n-1] = y[n-1];
    for (j = n-2; j >= 0; j = j-1)
      xc[j] = y[j]-u[j]*xc[j+1];
    tmp = xp; xp = xc; xc = tmp;
    tmp = sp; sp = sc; sc = tmp;
    }

  for (j = 0; j <= n; ++j)
    {
    r = (j+1)*h;
    printf("%16.8lf %16.8lf\n", r, xp[j]);
    }
  free(a); free(b); free(c); free(y); free(g); free(w);
  free(v); free(u); free(xp); free(xc); free(sp); free(sc);
  return 0;
}
