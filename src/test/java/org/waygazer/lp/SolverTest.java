package org.waygazer.lp;

import org.junit.jupiter.api.Test;
import org.waygazer.lp.SolverModels.Result;
import org.waygazer.lp.SolverModels.StandardLP;
import org.waygazer.lp.SolverModels.Status;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SolverTest {

    @Test
    void allSolversMatchKnownOptimum() {
        // min -3x1 - 2x2  s.t.  x1 + x2 + s1 = 4,  2x1 + x2 + s2 = 5,  x >= 0
        // Optimal solution: x1 = 1, x2 = 3, obj = -9
        double[][] A = {
                {1, 1, 1, 0},
                {2, 1, 0, 1}
        };
        double[] b = {4, 5};
        double[] c = {-3, -2, 0, 0};

        Result affine = KarmarkarAffineSolver.solveStandardForm(A, b, c, 500, 1e-8);
        Result proj = KarmarkarProjectiveSolver.solve(A, b, c, 1000, 1e-8);
        Result pd = PrimalDualLPSolver.solveBasicPD(A, b, c, 100, 1e-8);
        Result meh = PrimalDualLPSolver.solveMehrotra(A, b, c, 100, 1e-8);

        for (Result r : new Result[]{affine, proj, pd, meh}) {
            assertTrue(r.converged(), r.solver() + " should converge, status " + r.status());
            assertEquals(-9.0, r.objective(), 1e-5, r.solver());
        }
    }

    @Test
    void solversAgreeOnRandomProblems() {
        for (long seed = 42; seed < 45; seed++) {
            StandardLP lp = RandomLPGenerator.generate(20, 60, 1.0, seed);
            Result reference = PrimalDualLPSolver.solveMehrotra(lp.A(), lp.b(), lp.c(), 200, 1e-8);
            assertTrue(reference.converged());
            Result[] others = {
                    KarmarkarAffineSolver.solveStandardForm(lp.A(), lp.b(), lp.c(), 500, 1e-8),
                    KarmarkarProjectiveSolver.solve(lp.A(), lp.b(), lp.c(), 2000, 1e-8),
                    PrimalDualLPSolver.solveBasicPD(lp.A(), lp.b(), lp.c(), 200, 1e-8)
            };
            for (Result r : others) {
                assertTrue(r.converged(), r.solver() + " seed " + seed + ": " + r.status());
                double diff = Math.abs(r.objective() - reference.objective())
                        / (1.0 + Math.abs(reference.objective()));
                assertTrue(diff < 1e-6, r.solver() + " seed " + seed + " differs by " + diff);
            }
        }
    }

    @Test
    void unboundedProblemIsReported() {
        // min -x1 - x2  s.t.  x1 - x2 = 0,  x >= 0
        double[][] A = {{1, -1}};
        double[] b = {0};
        double[] c = {-1, -1};

        assertEquals(Status.UNBOUNDED, KarmarkarAffineSolver.solveStandardForm(A, b, c, 500, 1e-8).status());
        assertEquals(Status.UNBOUNDED, PrimalDualLPSolver.solveMehrotra(A, b, c, 500, 1e-8).status());
    }

    @Test
    void normalMatrixMatchesNaiveProduct() {
        Random rng = new Random(1);
        for (int m : new int[]{5, 67, 130}) {
            int n = 3 * m + 1;
            double[] a = new double[m * n];
            double[] d2 = new double[n];
            for (int i = 0; i < a.length; i++) a[i] = rng.nextGaussian();
            for (int j = 0; j < n; j++) d2[j] = 0.1 + rng.nextDouble();

            double[] mat = new double[m * m];
            LinearAlgebra.computeNormalMatrixLower(a, d2, mat, m, n, 1e-3);

            for (int i = 0; i < m; i++) {
                for (int j = 0; j <= i; j++) {
                    double expected = (i == j) ? 1e-3 : 0.0;
                    for (int k = 0; k < n; k++) expected += a[i * n + k] * d2[k] * a[j * n + k];
                    assertEquals(expected, mat[i * m + j], 1e-9 * (1 + Math.abs(expected)));
                }
            }
        }
    }

    @Test
    void choleskySolvesSymmetricPositiveDefiniteSystem() {
        Random rng = new Random(2);
        for (int m : new int[]{3, 64, 200, 301}) {
            double[] mat = new double[m * m];
            for (int i = 0; i < m; i++) {
                for (int j = 0; j <= i; j++) mat[i * m + j] = mat[j * m + i] = rng.nextDouble() - 0.5;
                mat[i * m + i] = m + 1;
            }
            double[] rhs = new double[m];
            for (int i = 0; i < m; i++) rhs[i] = rng.nextGaussian();

            double[] factor = new double[m * m];
            double[] z = new double[m];
            double[] x = new double[m];
            assertTrue(LinearAlgebra.factorCholeskyFlat(mat.clone(), factor, m));
            LinearAlgebra.solveWithFactorFlat(factor, rhs, z, x, m);

            for (int i = 0; i < m; i++) {
                double sum = 0.0;
                for (int j = 0; j < m; j++) sum += mat[i * m + j] * x[j];
                assertEquals(rhs[i], sum, 1e-9);
            }
        }
    }
}
