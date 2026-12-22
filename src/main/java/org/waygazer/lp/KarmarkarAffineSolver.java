package org.waygazer.lp;

import org.waygazer.lp.SolverModels.IterationRecord;
import org.waygazer.lp.SolverModels.Result;
import org.waygazer.lp.SolverModels.Status;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.waygazer.lp.LinearAlgebra.*;

/**
 * Primal affine scaling (Dikin) with a Big-M artificial variable for
 *   min c^T x  s.t.  Ax = b, x >= 0.
 * Each iteration rescales the variables around the current point and steps along the
 * scaled steepest-descent direction. This is not Karmarkar's projective algorithm;
 * see {@link KarmarkarProjectiveSolver} for that. Reported as "affine" in benchmarks.
 */
public final class KarmarkarAffineSolver {

    private KarmarkarAffineSolver() {}

    /** Primal affine scaling on standard form: min c^T x s.t. Ax = b, x >= 0. */
    public static Result solveStandardForm(double[][] A, double[] b, double[] c, int maxIter, double tol) {
        return solveStandardForm(A, b, c, maxIter, tol, true);
    }

    public static Result solveStandardForm(double[][] A, double[] b, double[] c, int maxIter, double tol,
                                           boolean recordHistory) {
        int m = A.length;
        int n = c.length;
        int nAug = n + 1;

        double bigM = 1e2 * (1.0 + norm2(c));
        double[] cAug = Arrays.copyOf(c, nAug);
        cAug[n] = bigM;

        // A_aug = [A | b - A*1], so that x = 1 is feasible
        Tensor2D aAug = new Tensor2D(m, nAug);
        double[] aRaw = aAug.raw();
        for (int i = 0; i < m; i++) {
            double rowSum = 0.0;
            for (int j = 0; j < n; j++) {
                aRaw[i * nAug + j] = A[i][j];
                rowSum += A[i][j];
            }
            aRaw[i * nAug + n] = b[i] - rowSum;
        }

        double[] mRaw = new double[m * m];
        double[] lFlat = new double[m * m];

        double[] x = new double[nAug];
        Arrays.fill(x, 1.0);

        double[] d2 = new double[nAug];
        double[] d2c = new double[nAug];
        double[] rhs = new double[m];
        double[] z = new double[m];
        double[] y = new double[m];
        double[] aty = new double[nAug];
        double[] rDual = new double[nAug];
        double[] scaledDir = new double[nAug];
        double[] dx = new double[nAug];
        double[] res = new double[m];
        double[] w = new double[m];
        double[] atw = new double[nAug];

        double bNorm = Math.max(1.0, norm2(b));
        double cNorm = Math.max(1.0, norm2(c));
        double beta = 0.95;
        int stallCount = 0;
        int stallLimit = 25;
        double prevObj = Double.POSITIVE_INFINITY;

        List<IterationRecord> history = new ArrayList<>();
        long t0 = System.nanoTime();

        for (int iter = 0; iter < maxIter; iter++) {
            for (int j = 0; j < nAug; j++) {
                d2[j] = x[j] * x[j];
            }

            // M = A_aug * X^2 * A_aug^T (lower triangle)
            computeNormalMatrixLower(aRaw, d2, mRaw, m, nAug, 1e-12);
            if (!factorRegularized(mRaw, lFlat, m)) {
                return finish(Status.NUMERICAL_FAILURE, x, y, rDual, c, iter, t0, history);
            }

            // Pull x back onto A_aug x = b; round-off otherwise accumulates
            aAug.matVecAdd(x, null, res);
            for (int i = 0; i < m; i++) res[i] = b[i] - res[i];
            solveWithFactorFlat(lFlat, res, z, w, m);
            aAug.transposeMatVec(w, atw);
            for (int j = 0; j < nAug; j++) {
                x[j] = Math.max(x[j] + d2[j] * atw[j], 1e-15);
            }

            aAug.matVecAdd(x, null, res);
            double rpSq = 0.0;
            for (int i = 0; i < m; i++) rpSq += (b[i] - res[i]) * (b[i] - res[i]);
            double rpNorm = Math.sqrt(rpSq) / bNorm;

            for (int j = 0; j < nAug; j++) d2c[j] = d2[j] * cAug[j];
            aAug.matVecAdd(d2c, null, rhs);
            solveWithFactorFlat(lFlat, rhs, z, y, m);
            aAug.transposeMatVec(y, aty);

            double dualInfeas = 0.0;
            double gap = 0.0;
            for (int j = 0; j < nAug; j++) {
                rDual[j] = cAug[j] - aty[j];
                scaledDir[j] = x[j] * rDual[j];
                if (rDual[j] < 0.0) dualInfeas += rDual[j] * rDual[j];
                gap += x[j] * Math.max(rDual[j], 0.0);
            }
            double rdNorm = Math.sqrt(dualInfeas) / cNorm;
            double dirNorm = norm2(scaledDir);
            double mu = gap / n;
            double obj = 0.0;
            for (int j = 0; j < n; j++) obj += c[j] * x[j];

            if (obj < SolverModels.UNBOUNDED_OBJECTIVE) {
                return finish(Status.UNBOUNDED, x, y, rDual, c, iter, t0, history);
            }
            if (!Double.isFinite(obj + rpNorm + rdNorm + mu)) {
                return finish(Status.NUMERICAL_FAILURE, x, y, rDual, c, iter, t0, history);
            }

            Status status = null;
            double alpha = 0.0;
            if (rpNorm < tol && rdNorm < tol && mu < tol && x[n] < tol) {
                status = Status.OPTIMAL;
            } else {
                double relChange = Math.abs(obj - prevObj) / (1.0 + Math.abs(prevObj));
                stallCount = (iter > 0 && relChange < 1e-12) ? stallCount + 1 : 0;
                prevObj = obj;
                if (stallCount >= stallLimit || dirNorm < 1e-14) {
                    status = Status.STALLED;
                } else {
                    for (int j = 0; j < nAug; j++) {
                        dx[j] = -x[j] * (scaledDir[j] / dirNorm);
                    }
                    double maxStep = maxStepRaw(x, dx);
                    if (maxStep == Double.POSITIVE_INFINITY) {
                        // No component decreases: an improving ray
                        status = Status.UNBOUNDED;
                    } else {
                        alpha = beta * maxStep;
                    }
                }
            }

            if (recordHistory) {
                history.add(new IterationRecord("affine", iter, obj, mu, rpNorm, rdNorm, alpha,
                        Double.NaN, Double.NaN, (System.nanoTime() - t0) / 1e6, Arrays.copyOf(x, n)));
            }
            if (status != null) {
                return finish(status, x, y, rDual, c, iter, t0, history);
            }

            for (int j = 0; j < nAug; j++) {
                x[j] = Math.max(x[j] + alpha * dx[j], 1e-15);
            }
        }

        return finish(Status.ITERATION_LIMIT, x, y, rDual, c, maxIter, t0, history);
    }

    private static Result finish(Status status, double[] x, double[] y, double[] rDual, double[] c,
                                 int iter, long t0, List<IterationRecord> history) {
        double totalMs = (System.nanoTime() - t0) / 1e6;
        int n = c.length;
        double[] xOrig = Arrays.copyOf(x, n);
        return new Result("affine", xOrig, y.clone(), Arrays.copyOf(rDual, n), dot(c, xOrig),
                iter, status, totalMs, history);
    }
}