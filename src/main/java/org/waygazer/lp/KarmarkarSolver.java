package org.waygazer.lp;

import org.waygazer.lp.SolverModels.IterationRecord;
import org.waygazer.lp.SolverModels.Result;
import org.waygazer.lp.SolverModels.Status;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.waygazer.lp.LinearAlgebra.*;

/**
 * Two related solvers:
 *  1. {@link #solveCanonical}: Karmarkar-style projective scaling on canonical form
 *       min c^T x  s.t.  Ax = 0, sum(x) = 1, x >= 0
 *     (assumes the optimal value is 0).
 *  2. {@link #solveStandardForm}: primal affine scaling (Dikin) with a Big-M artificial
 *     variable for min c^T x  s.t.  Ax = b, x >= 0. Reported as "karmarkar" in benchmarks,
 *     but it is not Karmarkar's projective algorithm.
 */
public final class KarmarkarSolver {

    private KarmarkarSolver() {}

    /**
     * Classic Karmarkar projective scaling on canonical form:
     *   min c^T x  s.t.  A x = 0, 1^T x = 1, x >= 0
     * with strictly feasible center x0 = (1/n, ..., 1/n).
     */
    public static Result solveCanonical(double[][] A, double[] c, int maxIter, double tol, double alpha) {
        int m = A.length;
        int n = c.length;
        int rows = m + 1;

        double[] x = new double[n];
        Arrays.fill(x, 1.0 / n);

        // Inscribed sphere radius on the n-simplex
        double r = 1.0 / Math.sqrt((double) n * (n - 1));
        double stepRadius = alpha * r;

        // Reusable Tensor2D and flat Cholesky workspace
        Tensor2D bTensor = new Tensor2D(rows, n);
        Tensor2D btTensor = new Tensor2D(n, rows);
        Tensor2D bbtTensor = new Tensor2D(rows, rows);
        double[] bRaw = bTensor.raw();
        double[] btRaw = btTensor.raw();
        double[] bbtRaw = bbtTensor.raw();
        double[] lFlat = new double[rows * rows];

        double[] cHat = new double[n];
        double[] bc = new double[rows];
        double[] z = new double[rows];
        double[] lam = new double[rows];
        double[] btLam = new double[n];
        double[] cp = new double[n];
        double[] rp = new double[m];

        List<IterationRecord> history = new ArrayList<>();
        long t0 = System.nanoTime();

        for (int iter = 0; iter < maxIter; iter++) {
            double obj = dot(c, x);
            double elapsedMs = (System.nanoTime() - t0) / 1e6;

            for (int i = 0; i < m; i++) {
                double sum = 0.0;
                for (int j = 0; j < n; j++) sum += A[i][j] * x[j];
                rp[i] = sum;
            }
            double rpNorm = norm2(rp);

            if (Math.abs(obj) < tol) {
                history.add(new IterationRecord("karmarkar_canonical", iter, obj, Math.abs(obj),
                        rpNorm, Double.NaN, 0.0, Double.NaN, Double.NaN, elapsedMs, x.clone()));
                return new Result("karmarkar_canonical", x, new double[m], new double[n], obj, iter, Status.OPTIMAL, elapsedMs, history);
            }

            // Build B = [ A * D_k ; 1^T ] and B^T into flat Tensor2D buffers
            for (int i = 0; i < m; i++) {
                int rowOff = i * n;
                for (int j = 0; j < n; j++) {
                    double v = A[i][j] * x[j];
                    bRaw[rowOff + j] = v;
                    btRaw[j * rows + i] = v;
                }
            }
            int lastRowOff = m * n;
            for (int j = 0; j < n; j++) {
                bRaw[lastRowOff + j] = 1.0;
                btRaw[j * rows + m] = 1.0;
            }

            for (int j = 0; j < n; j++) {
                cHat[j] = x[j] * c[j];
            }

            // B * B^T via Tensor2D SIMD matMul
            bTensor.matMul(btTensor, bbtTensor);
            for (int i = 0; i < rows; i++) {
                bbtRaw[i * rows + i] += 1e-12;
            }
            if (!factorRegularized(bbtRaw, lFlat, rows)) {
                return new Result("karmarkar_canonical", x, new double[m], new double[n], obj, iter,
                        Status.NUMERICAL_FAILURE, (System.nanoTime() - t0) / 1e6, history);
            }

            // Project cHat onto null(B): cp = cHat - B^T (B B^T)^-1 B cHat
            bTensor.matVecAdd(cHat, null, bc);
            solveWithFactorFlat(lFlat, bc, z, lam, rows);
            bTensor.transposeMatVec(lam, btLam);

            for (int j = 0; j < n; j++) {
                cp[j] = cHat[j] - btLam[j];
            }
            double cpNorm = norm2(cp);
            if (cpNorm < 1e-14) {
                history.add(new IterationRecord("karmarkar_canonical", iter, obj, Math.abs(obj),
                        rpNorm, Double.NaN, 0.0, Double.NaN, Double.NaN, elapsedMs, x.clone()));
                return new Result("karmarkar_canonical", x, new double[m], new double[n], obj, iter, Status.STALLED, elapsedMs, history);
            }

            double[] xNext = new double[n];
            double denom = 0.0;
            for (int j = 0; j < n; j++) {
                double xPrime = (1.0 / n) - stepRadius * (cp[j] / cpNorm);
                xNext[j] = x[j] * Math.max(xPrime, 1e-15);
                denom += xNext[j];
            }
            for (int j = 0; j < n; j++) {
                xNext[j] /= denom;
            }

            history.add(new IterationRecord("karmarkar_canonical", iter, obj, Math.abs(obj),
                    rpNorm, Double.NaN, stepRadius, Double.NaN, Double.NaN, elapsedMs, x.clone()));
            x = xNext;
        }

        double totalMs = (System.nanoTime() - t0) / 1e6;
        return new Result("karmarkar_canonical", x, new double[m], new double[n], dot(c, x), maxIter, Status.ITERATION_LIMIT, totalMs, history);
    }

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
                history.add(new IterationRecord("karmarkar", iter, obj, mu, rpNorm, rdNorm, alpha,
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
        return new Result("karmarkar", xOrig, y.clone(), Arrays.copyOf(rDual, n), dot(c, xOrig),
                iter, status, totalMs, history);
    }
}
