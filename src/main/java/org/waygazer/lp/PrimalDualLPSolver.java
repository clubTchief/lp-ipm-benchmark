package org.waygazer.lp;

import org.waygazer.lp.SolverModels.IterationRecord;
import org.waygazer.lp.SolverModels.Result;
import org.waygazer.lp.SolverModels.Status;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.waygazer.lp.LinearAlgebra.*;

/**
 * Primal-Dual Interior-Point solvers (Basic Path-Following and Mehrotra Predictor-Corrector)
 * backed by Tensor2D for mat-vec operations and symmetric lower-triangle normal equations
 * M = A * D^2 * A^T solved via blocked/vectorized Cholesky.
 */
public final class PrimalDualLPSolver {

    private PrimalDualLPSolver() {}

    public static Result solveBasicPD(double[][] A, double[] b, double[] c, int maxIter, double tol) {
        return solveBasicPD(A, b, c, maxIter, tol, true);
    }

    public static Result solveBasicPD(double[][] A, double[] b, double[] c, int maxIter, double tol,
                                      boolean recordHistory) {
        return solveInternal("basic_pd", A, b, c, maxIter, tol, false, recordHistory);
    }

    public static Result solveMehrotra(double[][] A, double[] b, double[] c, int maxIter, double tol) {
        return solveMehrotra(A, b, c, maxIter, tol, true);
    }

    public static Result solveMehrotra(double[][] A, double[] b, double[] c, int maxIter, double tol,
                                       boolean recordHistory) {
        return solveInternal("mehrotra", A, b, c, maxIter, tol, true, recordHistory);
    }

    private static Result solveInternal(String name, double[][] A, double[] b, double[] c,
                                          int maxIter, double tol, boolean mehrotra,
                                          boolean recordHistory) {
        int m = A.length;
        int n = c.length;
        PhaseStats stats = currentStats();

        // Pack A once into a flat row-major Tensor2D (no A^T or PackedB needed)
        Tensor2D aTensor = new Tensor2D(m, n);
        double[] aRaw = aTensor.raw();
        for (int i = 0; i < m; i++) {
            System.arraycopy(A[i], 0, aRaw, i * n, n);
        }

        // Reusable workspace buffers
        double[] mRaw = new double[m * m];
        double[] lFlat = new double[m * m];

        double[] x = new double[n];
        double[] y = new double[m];
        double[] s = new double[n];
        Arrays.fill(x, 1.0);
        Arrays.fill(s, 1.0);

        double[] ax = new double[m];
        double[] rp = new double[m];
        double[] aty = new double[n];
        double[] rd = new double[n];
        double[] d2 = new double[n];

        double[] rxs = new double[n];
        double[] rhs = new double[m];
        double[] tmp = new double[n];
        double[] z = new double[m];
        double[] atdy = new double[n];

        double[] dxAff = new double[n];
        double[] dyAff = new double[m];
        double[] dsAff = new double[n];

        double[] dx = new double[n];
        double[] dy = new double[m];
        double[] ds = new double[n];

        double bNorm = Math.max(1.0, norm2(b));
        double cNorm = Math.max(1.0, norm2(c));
        double eta = 0.99;

        List<IterationRecord> history = new ArrayList<>();
        long t0 = System.nanoTime();

        for (int iter = 0; iter < maxIter; iter++) {
            // Residuals: rp = b - A*x, rd = c - A^T*y - s
            long tMv = System.nanoTime();
            aTensor.matVecAdd(x, null, ax);
            if (stats != null) {
                stats.matVecNanos += System.nanoTime() - tMv;
            }
            for (int i = 0; i < m; i++) {
                rp[i] = b[i] - ax[i];
            }

            long tMtv = System.nanoTime();
            aTensor.transposeMatVec(y, aty);
            if (stats != null) {
                stats.matTransposeVecNanos += System.nanoTime() - tMtv;
            }
            for (int j = 0; j < n; j++) {
                rd[j] = c[j] - aty[j] - s[j];
            }

            double mu = dot(x, s) / n;
            double rpNorm = norm2(rp) / bNorm;
            double rdNorm = norm2(rd) / cNorm;
            double obj = dot(c, x);
            double elapsedMs = (System.nanoTime() - t0) / 1e6;

            if (obj < SolverModels.UNBOUNDED_OBJECTIVE) {
                return new Result(name, x, y, s, obj, iter, Status.UNBOUNDED, elapsedMs, history);
            }
            if (!Double.isFinite(mu + rpNorm + rdNorm)) {
                return new Result(name, x, y, s, obj, iter, Status.NUMERICAL_FAILURE, elapsedMs, history);
            }

            if (rpNorm < tol && rdNorm < tol && mu < tol) {
                if (recordHistory) history.add(new IterationRecord(name, iter, obj, mu,
                        rpNorm, rdNorm, 0.0, 0.0, 0.0, elapsedMs, x.clone()));
                return new Result(name, x, y, s, obj, iter, Status.OPTIMAL, elapsedMs, history);
            }

            // Build scaled A: aScaled[i, j] = A[i, j] * (x[j] / s[j])
            for (int j = 0; j < n; j++) {
                d2[j] = x[j] / s[j];
            }

            // Symmetric lower-triangle normal matrix M = (A * D^2) * A^T + 1e-12 * I
            long tNorm = System.nanoTime();
            computeNormalMatrixLower(aRaw, d2, mRaw, m, n, 1e-12);
            if (stats != null) {
                stats.normalMatrixNanos += System.nanoTime() - tNorm;
            }

            long tChol = System.nanoTime();
            boolean factored = factorRegularized(mRaw, lFlat, m);
            if (stats != null) {
                stats.choleskyNanos += System.nanoTime() - tChol;
            }
            if (!factored) {
                return new Result(name, x, y, s, obj, iter, Status.NUMERICAL_FAILURE,
                        (System.nanoTime() - t0) / 1e6, history);
            }
            if (stats != null) {
                stats.iterations++; // counts factorized iterations only
            }

            double sigma;
            if (!mehrotra) {
                // Basic primal-dual path-following step
                sigma = 0.2;
                double sigmaMu = sigma * mu;
                for (int j = 0; j < n; j++) {
                    rxs[j] = -x[j] * s[j] + sigmaMu;
                }
                solveNormalSystem(aTensor, lFlat, x, s, rp, rd, rxs, tmp, rhs, z, atdy, dx, dy, ds, m, n, stats);
            } else {
                // 1. Predictor (affine-scaling) step with sigma = 0
                for (int j = 0; j < n; j++) {
                    rxs[j] = -x[j] * s[j];
                }
                solveNormalSystem(aTensor, lFlat, x, s, rp, rd, rxs, tmp, rhs, z, atdy, dxAff, dyAff, dsAff, m, n, stats);

                double alphaAffP = Math.min(1.0, maxStepRaw(x, dxAff));
                double alphaAffD = Math.min(1.0, maxStepRaw(s, dsAff));

                double muAff = 0.0;
                for (int j = 0; j < n; j++) {
                    muAff += (x[j] + alphaAffP * dxAff[j]) * (s[j] + alphaAffD * dsAff[j]);
                }
                muAff /= n;

                double ratio = mu > 0.0 ? Math.max(0.0, muAff / mu) : 0.0;
                sigma = Math.min(1.0, ratio * ratio * ratio);
                double sigmaMu = sigma * mu;

                // 2. Corrector step reusing the same Cholesky factor L
                for (int j = 0; j < n; j++) {
                    rxs[j] = -x[j] * s[j] - dxAff[j] * dsAff[j] + sigmaMu;
                }
                solveNormalSystem(aTensor, lFlat, x, s, rp, rd, rxs, tmp, rhs, z, atdy, dx, dy, ds, m, n, stats);
            }

            double alphaP = Math.min(1.0, eta * maxStepRaw(x, dx));
            double alphaD = Math.min(1.0, eta * maxStepRaw(s, ds));

            if (recordHistory) history.add(new IterationRecord(name, iter, obj, mu,
                    rpNorm, rdNorm, alphaP, alphaD, sigma, elapsedMs, x.clone()));

            for (int j = 0; j < n; j++) {
                x[j] = Math.max(x[j] + alphaP * dx[j], 1e-15);
                s[j] = Math.max(s[j] + alphaD * ds[j], 1e-15);
            }
            for (int i = 0; i < m; i++) {
                y[i] += alphaD * dy[i];
            }
        }

        double totalMs = (System.nanoTime() - t0) / 1e6;
        return new Result(name, x, y, s, dot(c, x), maxIter, Status.ITERATION_LIMIT, totalMs, history);
    }

    private static void solveNormalSystem(Tensor2D aTensor, double[] lFlat,
                                          double[] x, double[] s,
                                          double[] rp, double[] rd, double[] rxs,
                                          double[] tmp, double[] rhs, double[] z, double[] atdy,
                                          double[] dx, double[] dy, double[] ds,
                                          int m, int n, PhaseStats stats) {
        // rhs = rp + A * ((x * rd - rxs) / s)
        for (int j = 0; j < n; j++) {
            tmp[j] = (x[j] * rd[j] - rxs[j]) / s[j];
        }
        long tMv = System.nanoTime();
        aTensor.matVecAdd(tmp, rp, rhs);
        if (stats != null) {
            stats.matVecNanos += System.nanoTime() - tMv;
        }

        long tSolve = System.nanoTime();
        solveWithFactorFlat(lFlat, rhs, z, dy, m);
        if (stats != null) {
            stats.solveNanos += System.nanoTime() - tSolve;
        }

        long tMtv = System.nanoTime();
        aTensor.transposeMatVec(dy, atdy);
        if (stats != null) {
            stats.matTransposeVecNanos += System.nanoTime() - tMtv;
        }

        for (int j = 0; j < n; j++) {
            ds[j] = rd[j] - atdy[j];
            dx[j] = (rxs[j] - x[j] * ds[j]) / s[j];
        }
    }
}