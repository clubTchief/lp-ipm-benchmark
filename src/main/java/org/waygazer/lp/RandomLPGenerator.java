package org.waygazer.lp;

import org.waygazer.lp.SolverModels.StandardLP;

import java.util.Random;

public final class RandomLPGenerator {

    private RandomLPGenerator() {}

    /**
     * Generates a random m x n standard-form LP:
     *   min c^T x  s.t.  Ax = b, x >= 0
     * guaranteed to be both primal-feasible and bounded by construction.
     */
    public static StandardLP generate(int m, int n, double density, long seed) {
        if (m >= n) {
            throw new IllegalArgumentException("Expected m < n for standard form LP");
        }
        Random rng = new Random(seed);

        double[][] A = new double[m][n];
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                if (rng.nextDouble() <= density) {
                    A[i][j] = rng.nextGaussian();
                }
            }
        }

        // Plant an identity block on the last m columns to guarantee full row rank
        for (int i = 0; i < m; i++) {
            A[i][n - m + i] = 1.0;
        }

        // Strictly positive primal point -> b = A * x0
        double[] x0 = new double[n];
        for (int j = 0; j < n; j++) {
            x0[j] = 0.5 + 2.0 * rng.nextDouble();
        }
        double[] b = LinearAlgebra.matVec(A, x0);

        // Strictly feasible dual point -> c = A^T * y0 + s0
        double[] y0 = new double[m];
        for (int i = 0; i < m; i++) {
            y0[i] = rng.nextGaussian();
        }
        double[] s0 = new double[n];
        for (int j = 0; j < n; j++) {
            s0[j] = 0.5 + 2.0 * rng.nextDouble();
        }
        double[] aty = LinearAlgebra.matTransposeVec(A, y0);
        double[] c = new double[n];
        for (int j = 0; j < n; j++) {
            c[j] = aty[j] + s0[j];
        }

        return new StandardLP(A, b, c);
    }
}
