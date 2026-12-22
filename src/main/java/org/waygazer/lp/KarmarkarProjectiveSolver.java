package org.waygazer.lp;

import org.waygazer.lp.SolverModels.IterationRecord;
import org.waygazer.lp.SolverModels.Result;
import org.waygazer.lp.SolverModels.Status;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static org.waygazer.lp.LinearAlgebra.*;

/**
 * Karmarkar's projective algorithm for  min c^T x  s.t.  Ax = b, x >= 0.
 *
 * <p>Each iteration applies the projective transformation that sends the current point
 * to the centre of a simplex, steps along the projected steepest-descent direction,
 * and maps back. The unknown optimal value is handled with Todd-Burrell lower bounds.
 * A Big-M artificial column supplies the starting point x = 1. The step length comes
 * from a line search on Karmarkar's potential function.
 */
public final class KarmarkarProjectiveSolver {

    private static final String NAME = "projective";
    /** Karmarkar's short step, as a fraction of the inscribed-sphere radius. */
    private static final double SHORT_STEP = 0.25;

    private KarmarkarProjectiveSolver() {}

    public static Result solve(double[][] A, double[] b, double[] c, int maxIter, double tol) {
        return solve(A, b, c, maxIter, tol, true);
    }

    public static Result solve(double[][] A, double[] b, double[] c, int maxIter, double tol,
                               boolean recordHistory) {
        int m = A.length;
        int n = c.length;
        int nA = n + 1;          // with the artificial column
        int size = nA + 1;       // dimension of the simplex (homogenizing coordinate last)

        double bigM = 1e2 * (1.0 + norm2(c));
        double[] cA = Arrays.copyOf(c, nA);
        cA[n] = bigM;

        Tensor2D aTensor = new Tensor2D(m, nA);
        double[] aRaw = aTensor.raw();
        for (int i = 0; i < m; i++) {
            double rowSum = 0.0;
            for (int j = 0; j < n; j++) {
                aRaw[i * nA + j] = A[i][j];
                rowSum += A[i][j];
            }
            aRaw[i * nA + n] = b[i] - rowSum;
        }

        double[] x = new double[nA];
        Arrays.fill(x, 1.0);

        double[] k = new double[m * m];
        double[] lFlat = new double[m * m];
        double[] d2 = new double[nA];
        double[] tmpN = new double[nA];
        double[] tmpM = new double[m];
        double[] z = new double[m];
        double[] y1 = new double[m];
        double[] y2 = new double[m];
        double[] w = new double[m];
        double[] aty1 = new double[nA];
        double[] aty2 = new double[nA];
        double[] atw = new double[nA];
        double[] u = new double[size];
        double[] v = new double[size];
        double[] dir = new double[size];
        double[] cHat = new double[size];

        double bNorm = Math.max(1.0, norm2(b));
        // Starts far below any plausible optimum; raised by dual-feasible estimates
        double lower = -bigM * size;
        double dualBound = Double.NEGATIVE_INFINITY;
        double radius = 1.0 / Math.sqrt((double) size * (size - 1));

        List<IterationRecord> history = new ArrayList<>();
        long t0 = System.nanoTime();

        for (int iter = 0; iter < maxIter; iter++) {
            for (int j = 0; j < nA; j++) d2[j] = x[j] * x[j];

            // K = A D^2 A^T + b b^T  (normal matrix of [A D, -b])
            computeNormalMatrixLower(aRaw, d2, k, m, nA, 1e-12);
            for (int i = 0; i < m; i++) {
                for (int j = 0; j <= i; j++) k[i * m + j] += b[i] * b[j];
            }
            if (!factorRegularized(k, lFlat, m)) {
                return finish(Status.NUMERICAL_FAILURE, x, y1, c, iter, t0, history);
            }
            solveWithFactorFlat(lFlat, b, z, y2, m);
            double bKb = dot(b, y2);

            // Remove round-off drift from Ax = b (Sherman-Morrison recovers (A D^2 A^T)^-1)
            aTensor.matVecAdd(x, null, tmpM);
            for (int i = 0; i < m; i++) tmpM[i] = b[i] - tmpM[i];
            solveWithFactorFlat(lFlat, tmpM, z, w, m);
            if (1.0 - bKb > 1e-12) {
                double factor = dot(b, w) / (1.0 - bKb);
                for (int i = 0; i < m; i++) w[i] += factor * y2[i];
            }
            aTensor.transposeMatVec(w, atw);
            for (int j = 0; j < nA; j++) x[j] = Math.max(x[j] + d2[j] * atw[j], 1e-15);

            // Dual estimate y(lower) = y1 + lower * y2
            for (int j = 0; j < nA; j++) tmpN[j] = d2[j] * cA[j];
            aTensor.matVecAdd(tmpN, null, tmpM);
            solveWithFactorFlat(lFlat, tmpM, z, y1, m);
            aTensor.transposeMatVec(y1, aty1);
            aTensor.transposeMatVec(y2, aty2);

            // Projected cost before removing the mean: p(lower) = u + lower * v
            for (int j = 0; j < nA; j++) {
                u[j] = x[j] * (cA[j] - aty1[j]);
                v[j] = -x[j] * aty2[j];
            }
            u[nA] = dot(b, y1);
            v[nA] = dot(b, y2) - 1.0;

            // Todd-Burrell update: if p(lower) >= 0 the estimate is dual feasible
            boolean dualFeasible = true;
            double highest = Double.POSITIVE_INFINITY;
            for (int j = 0; j < size; j++) {
                if (u[j] + lower * v[j] < 0.0) dualFeasible = false;
                if (v[j] < 0.0) highest = Math.min(highest, -u[j] / v[j]);
            }
            if (dualFeasible && highest < Double.POSITIVE_INFINITY && highest > lower) {
                lower = highest;
                dualBound = Math.max(dualBound, dot(b, y1) + lower * dot(b, y2));
            }

            double obj = 0.0;
            for (int j = 0; j < n; j++) obj += c[j] * x[j];
            aTensor.matVecAdd(x, null, tmpM);
            double rpSq = 0.0;
            for (int i = 0; i < m; i++) rpSq += (b[i] - tmpM[i]) * (b[i] - tmpM[i]);
            double rpNorm = Math.sqrt(rpSq) / bNorm;
            double gap = (obj + bigM * x[n] - dualBound) / (1.0 + Math.abs(obj));

            if (obj < SolverModels.UNBOUNDED_OBJECTIVE) {
                return finish(Status.UNBOUNDED, x, y1, c, iter, t0, history);
            }

            Status status = null;
            double step = 0.0;
            if (Math.abs(gap) < tol && rpNorm < tol && x[n] < tol) {
                status = Status.OPTIMAL;
            } else {
                // Direction: -(p - mean(p) e), a unit vector
                double mean = 0.0;
                for (int j = 0; j < size; j++) {
                    dir[j] = u[j] + lower * v[j];
                    mean += dir[j];
                }
                mean /= size;
                double norm = 0.0;
                for (int j = 0; j < size; j++) {
                    dir[j] = mean - dir[j];
                    norm += dir[j] * dir[j];
                }
                norm = Math.sqrt(norm);
                for (int j = 0; j < nA; j++) cHat[j] = x[j] * cA[j];
                cHat[nA] = -lower;

                if (!(norm > 0.0) || !Double.isFinite(norm)) {
                    status = Status.STALLED;
                } else {
                    for (int j = 0; j < size; j++) dir[j] /= norm;
                    step = lineSearch(dir, cHat, radius);
                    double last = 1.0 / size + step * dir[nA];
                    if (recordHistory) record(history, iter, obj, gap, rpNorm, step, t0, x, n);
                    // Inverse projective transformation
                    for (int j = 0; j < nA; j++) {
                        x[j] = Math.max(x[j] * (1.0 / size + step * dir[j]) / last, 1e-15);
                    }
                }
            }
            if (status != null) {
                if (recordHistory) record(history, iter, obj, gap, rpNorm, step, t0, x, n);
                return finish(status, x, y1, c, iter, t0, history);
            }
        }
        return finish(Status.ITERATION_LIMIT, x, y1, c, maxIter, t0, history);
    }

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

    /** Golden-section search for the step minimizing the potential along e/N + t * dir. */
    private static double lineSearch(double[] dir, double[] cHat, double radius) {
        int size = dir.length;
        double g0 = 0.0, g1 = 0.0, limit = Double.POSITIVE_INFINITY;
        for (int j = 0; j < size; j++) {
            g0 += cHat[j] / size;
            g1 += cHat[j] * dir[j];
            if (dir[j] < 0.0) limit = Math.min(limit, -1.0 / (size * dir[j]));
        }
        double lo = 0.0, hi = 0.99 * limit;
        double ratio = 0.6180339887498949;
        double t1 = hi - ratio * (hi - lo), t2 = lo + ratio * (hi - lo);
        double f1 = potential(t1, dir, g0, g1), f2 = potential(t2, dir, g0, g1);
        for (int it = 0; it < 40; it++) {
            if (f1 < f2) {
                hi = t2; t2 = t1; f2 = f1;
                t1 = hi - ratio * (hi - lo); f1 = potential(t1, dir, g0, g1);
            } else {
                lo = t1; t1 = t2; f1 = f2;
                t2 = lo + ratio * (hi - lo); f2 = potential(t2, dir, g0, g1);
            }
        }
        double best = f1 < f2 ? t1 : t2;
        double shortStep = SHORT_STEP * radius;
        return potential(shortStep, dir, g0, g1) < Math.min(f1, f2) ? shortStep : best;
    }

    /** N ln(c^T y) - sum ln(y_j) */
    private static double potential(double t, double[] dir, double g0, double g1) {
        int size = dir.length;
        double value = g0 + t * g1;
        if (value <= 0.0) return Double.MAX_VALUE; // beyond the bound: not comparable
        double sum = size * Math.log(value);
        for (double d : dir) sum -= Math.log(1.0 / size + t * d);
        return sum;
    }

    private static void record(List<IterationRecord> history, int iter, double obj, double gap,
                               double rpNorm, double step, long t0, double[] x, int n) {
        history.add(new IterationRecord(NAME, iter, obj, Math.abs(gap), rpNorm, Double.NaN, step,
                Double.NaN, Double.NaN, (System.nanoTime() - t0) / 1e6, Arrays.copyOf(x, n)));
    }

    private static Result finish(Status status, double[] x, double[] y, double[] c,
                                 int iter, long t0, List<IterationRecord> history) {
        double totalMs = (System.nanoTime() - t0) / 1e6;
        double[] xOrig = Arrays.copyOf(x, c.length);
        // Dual slacks are not tracked by this method
        return new Result(NAME, xOrig, y.clone(), new double[c.length], dot(c, xOrig),
                iter, status, totalMs, history);
    }
}