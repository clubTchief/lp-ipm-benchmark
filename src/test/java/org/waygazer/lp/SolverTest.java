package org.waygazer.lp;

import org.junit.jupiter.api.Test;
import org.waygazer.lp.SolverModels.Result;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SolverTest {

    @Test
    void allThreeSolversMatchKnownOptimum() {
        // min -3x1 - 2x2  s.t.  x1 + x2 + s1 = 4,  2x1 + x2 + s2 = 5,  x >= 0
        // Optimal solution: x1 = 1, x2 = 3, obj = -9
        double[][] A = {
                {1, 1, 1, 0},
                {2, 1, 0, 1}
        };
        double[] b = {4, 5};
        double[] c = {-3, -2, 0, 0};

        Result k = KarmarkarSolver.solveStandardForm(A, b, c, 500, 1e-6);
        Result pd = PrimalDualLPSolver.solveBasicPD(A, b, c, 100, 1e-8);
        Result meh = PrimalDualLPSolver.solveMehrotra(A, b, c, 100, 1e-8);

        assertTrue(pd.converged(), "Basic PD should converge");
        assertTrue(meh.converged(), "Mehrotra should converge");
        assertEquals(-9.0, pd.objective(), 1e-5);
        assertEquals(-9.0, meh.objective(), 1e-5);
        assertEquals(-9.0, k.objective(), 1e-2);
    }
}
