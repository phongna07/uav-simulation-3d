/* Reference harness around the real MUMPS 5.8.2 (libcoinmumps from the CasADi wheel),
 * configured exactly as IPOPT's MumpsSolverInterface does.  Used only to validate the
 * Rust port (rust/ipopt-rs/src/mumps) on identical matrices.  Not part of any runtime path. */
#include <stdlib.h>
#include <string.h>
#include "dmumps_c.h"
#define USE_COMM_WORLD -987654

typedef struct { DMUMPS_STRUC_C m; int *irn, *jcn; double *a; } Ref;

void *mref_new(int n, int nz, const int *irn, const int *jcn, double pivtol,
               int perm_scaling, int pivot_order, int scaling) {
  Ref *r = calloc(1, sizeof(Ref));
  r->m.job = -1; r->m.par = 1; r->m.sym = 2; r->m.comm_fortran = USE_COMM_WORLD;
  dmumps_c(&r->m);
  r->m.icntl[0] = 0; r->m.icntl[1] = 0; r->m.icntl[2] = 0; r->m.icntl[3] = 0;
  r->irn = malloc(sizeof(int) * nz); r->jcn = malloc(sizeof(int) * nz); r->a = malloc(sizeof(double) * nz);
  memcpy(r->irn, irn, sizeof(int) * nz); memcpy(r->jcn, jcn, sizeof(int) * nz);
  r->m.n = n; r->m.nz = nz; r->m.irn = r->irn; r->m.jcn = r->jcn; r->m.a = r->a;
  r->m.icntl[5] = perm_scaling; r->m.icntl[6] = pivot_order; r->m.icntl[7] = scaling;
  r->m.icntl[9] = 0; r->m.icntl[12] = 1; r->m.icntl[13] = 1000; r->m.cntl[0] = pivtol;
  return r;
}
void mref_set_pivtol(void *h, double pivtol) { ((Ref *)h)->m.cntl[0] = pivtol; }
void mref_set_icntl(void *h, int i, int v) { ((Ref *)h)->m.icntl[i] = v; }
int mref_analyze(void *h, const double *a) {
  Ref *r = h; memcpy(r->a, a, sizeof(double) * r->m.nz); r->m.job = 1; dmumps_c(&r->m); return r->m.info[0];
}
int mref_factor(void *h, const double *a) {
  Ref *r = h; memcpy(r->a, a, sizeof(double) * r->m.nz); r->m.job = 2; dmumps_c(&r->m); return r->m.info[0];
}
int mref_solve(void *h, double *rhs) {
  Ref *r = h; r->m.rhs = rhs; r->m.job = 3; dmumps_c(&r->m); return r->m.info[0];
}
void mref_infog(void *h, int *info, int *infog, double *rinfog) {
  Ref *r = h; memcpy(info, r->m.info, 80 * sizeof(int)); memcpy(infog, r->m.infog, 80 * sizeof(int));
  memcpy(rinfog, r->m.rinfog, 40 * sizeof(double));
}
void mref_keep(void *h, int *keep) { memcpy(keep, ((Ref *)h)->m.keep, 500 * sizeof(int)); }
int mref_sym_perm(void *h, int *out) {
  Ref *r = h; if (!r->m.sym_perm) return 0; memcpy(out, r->m.sym_perm, sizeof(int) * r->m.n); return 1;
}
int mref_scaling(void *h, double *row, double *col) {
  Ref *r = h; int got = 0;
  if (r->m.rowsca) { memcpy(row, r->m.rowsca, sizeof(double) * r->m.n); got |= 1; }
  if (r->m.colsca) { memcpy(col, r->m.colsca, sizeof(double) * r->m.n); got |= 2; }
  return got;
}
void mref_free(void *h) {
  Ref *r = h; r->m.job = -2; dmumps_c(&r->m); free(r->irn); free(r->jcn); free(r->a); free(r);
}
