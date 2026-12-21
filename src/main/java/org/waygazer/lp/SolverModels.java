package org.waygazer.lp;

import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;

public final class SolverModels {

    private SolverModels() {}

    public record StandardLP(double[][] A, double[] b, double[] c) {}

    public enum Status { OPTIMAL, UNBOUNDED, STALLED, ITERATION_LIMIT, NUMERICAL_FAILURE }

    /** Heuristic: a minimization objective below this is treated as unbounded. */
    public static final double UNBOUNDED_OBJECTIVE = -1e12;

    public record IterationRecord(
            String solver,
            int iter,
            double objective,
            double mu,
            double rpNorm,
            double rdNorm,
            double alphaP,
            double alphaD,
            double sigma,
            double elapsedMs,
            double[] x
    ) {}

    public record Result(
            String solver,
            double[] x,
            double[] y,
            double[] s,
            double objective,
            int iterations,
            Status status,
            double totalMs,
            List<IterationRecord> history
    ) {
        public boolean converged() {
            return status == Status.OPTIMAL;
        }
    }

    public static void writeCsv(Path outputPath, List<IterationRecord> allRecords) throws IOException {
        if (allRecords.isEmpty()) return;
        int n = allRecords.getFirst().x().length;

        try (PrintWriter pw = new PrintWriter(Files.newBufferedWriter(outputPath))) {
            StringBuilder header = new StringBuilder(
                    "solver,iter,objective,mu,rp_norm,rd_norm,alpha_p,alpha_d,sigma,elapsed_ms"
            );
            for (int j = 0; j < n; j++) header.append(",x").append(j);
            pw.println(header);

            for (IterationRecord r : allRecords) {
                pw.printf(Locale.ROOT, "%s,%d,%.10f,%.6e,%.6e,%.6e,%.6f,%.6f,%.6f,%.4f",
                        r.solver(), r.iter(), r.objective(), r.mu(),
                        r.rpNorm(), r.rdNorm(), r.alphaP(), r.alphaD(),
                        r.sigma(), r.elapsedMs());
                for (double xj : r.x()) {
                    pw.printf(Locale.ROOT, ",%.8f", xj);
                }
                pw.println();
            }
        }
    }
}
