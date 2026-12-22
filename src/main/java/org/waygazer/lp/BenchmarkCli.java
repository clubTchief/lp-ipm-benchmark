package org.waygazer.lp;

import org.waygazer.lp.SolverModels.IterationRecord;
import org.waygazer.lp.SolverModels.Result;
import org.waygazer.lp.SolverModels.StandardLP;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

public class BenchmarkCli {

    public static void main(String[] args) throws IOException {
        String sizesArg = "20x60,50x150,100x300";
        String solversArg = "affine,basic_pd,mehrotra";
        double density = 1.0;
        int runs = 5;
        int warmup = 20;
        long baseSeed = 42L;
        int maxIter = 500;
        double tol = 1e-8;
        String csvPath = null;
        boolean phases = false;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--sizes" -> sizesArg = nextArg(args, ++i, "--sizes");
                case "--solvers" -> solversArg = nextArg(args, ++i, "--solvers");
                case "--density" -> density = Double.parseDouble(nextArg(args, ++i, "--density"));
                case "--runs" -> runs = Integer.parseInt(nextArg(args, ++i, "--runs"));
                case "--warmup" -> warmup = Integer.parseInt(nextArg(args, ++i, "--warmup"));
                case "--seed" -> baseSeed = Long.parseLong(nextArg(args, ++i, "--seed"));
                case "--max-iter" -> maxIter = Integer.parseInt(nextArg(args, ++i, "--max-iter"));
                case "--tol" -> tol = Double.parseDouble(nextArg(args, ++i, "--tol"));
                case "--phases" -> phases = true;
                case "--csv" -> csvPath = nextArg(args, ++i, "--csv");
                case "--help", "-h" -> {
                    System.out.println("""
                            Usage: mvn exec:exec -Dexec.args="[options]"
                              --sizes <list>     Comma-separated mxn sizes (default: 20x60,50x150,100x300)
                              --solvers <list>   Comma-separated solvers: affine,projective,basic_pd,mehrotra
                                                 affine = affine scaling, projective = Karmarkar's projective method
                                                 (default: affine,basic_pd,mehrotra)
                              --density <double> Non-zero fraction in A (default: 1.0)
                              --runs <int>       Timed runs per size (default: 5)
                              --warmup <int>     Warmup runs before timing (default: 20)
                              --seed <long>      Base RNG seed (default: 42)
                              --max-iter <int>   Safety iteration cap (default: 500)
                              --tol <double>     Convergence tolerance (default: 1e-8)
                              --phases           Print a per-phase timing table (basic_pd and mehrotra)
                              --csv <path>       Optional CSV path for the final run's trajectory (solved again, untimed)
                            """);
                    return;
                }
                default -> System.err.println("Ignoring unknown argument: " + args[i]);
            }
        }

        Set<String> enabledSolvers = parseSolvers(solversArg);
        for (String name : enabledSolvers) {
            if (!java.util.List.of("affine", "projective", "basic_pd", "mehrotra").contains(name)) {
                System.err.println("Ignoring unknown solver: " + name
                        + (name.equals("karmarkar") ? " (renamed: use affine or projective)" : ""));
            }
        }
        boolean runAffine = enabledSolvers.contains("affine");
        boolean runBasicPd = enabledSolvers.contains("basic_pd");
        boolean runMehrotra = enabledSolvers.contains("mehrotra");
        boolean runProjective = enabledSolvers.contains("projective");

        if (!runAffine && !runBasicPd && !runMehrotra && !runProjective) {
            throw new IllegalArgumentException(
                    "No valid solvers selected in --solvers " + solversArg
                            + " (valid: affine, projective, basic_pd, mehrotra)");
        }

        String[] sizeTokens = sizesArg.split(",");

        System.out.printf("LP Benchmark Sweep | solvers=%s | density=%.2f | runs=%d | warmup=%d | tol=%.1e%n%n",
                String.join(",", enabledSolvers), density, runs, warmup, tol);
        System.out.printf("%-10s | %-10s | %10s | %13s | %9s | %12s%n",
                "Size", "Solver", "Conv Iter", "Med Time (ms)", "Converged", "Max Obj Diff");
        System.out.println("-----------+------------+------------+---------------+-----------+-------------");

        List<IterationRecord> lastCsvRecords = new ArrayList<>();
        List<String> phaseRows = new ArrayList<>();
        List<String> solvers = enabledSolvers.stream()
                .filter(s -> s.equals("affine") || s.equals("projective") || s.equals("basic_pd") || s.equals("mehrotra"))
                .toList();
        // Objectives are compared with mehrotra when enabled, else with the first solver
        int ref = Math.max(0, solvers.indexOf("mehrotra"));

        for (String token : sizeTokens) {
            String[] dims = token.trim().toLowerCase(Locale.ROOT).split("x");
            int m = Integer.parseInt(dims[0]);
            int n = Integer.parseInt(dims[1]);
            String label = m + "x" + n;

            if (warmup > 0) {
                StandardLP warmLp = RandomLPGenerator.generate(m, n, density, baseSeed);
                for (int w = 0; w < warmup; w++) {
                    for (String s : solvers) solve(s, warmLp, maxIter, tol, false);
                }
            }

            int k = solvers.size();
            double[][] times = new double[k][runs];
            long[] iterSum = new long[k];
            int[] conv = new int[k];
            double[] maxDiff = new double[k];

            PhaseStats[] stats = new PhaseStats[k];
            for (int i = 0; i < k; i++) stats[i] = new PhaseStats();

            for (int r = 0; r < runs; r++) {
                StandardLP lp = RandomLPGenerator.generate(m, n, density, baseSeed + r);
                Result[] res = new Result[k];
                for (int i = 0; i < k; i++) {
                    PhaseStats run = new PhaseStats();
                    if (phases) LinearAlgebra.setStats(run);
                    try {
                        res[i] = solve(solvers.get(i), lp, maxIter, tol, false);
                    } finally {
                        LinearAlgebra.setStats(null);
                    }
                    times[i][r] = res[i].totalMs();
                    run.otherNanos = Math.max(0L, (long) (res[i].totalMs() * 1e6) - run.totalNanos());
                    stats[i].addFrom(run);
                    if (res[i].converged()) {
                        conv[i]++;
                        iterSum[i] += res[i].iterations();
                    }
                }
                for (int i = 0; i < k; i++) {
                    if (res[i].converged() && res[ref].converged()) {
                        double diff = Math.abs(res[i].objective() - res[ref].objective())
                                / (1.0 + Math.abs(res[ref].objective()));
                        maxDiff[i] = Math.max(maxDiff[i], diff);
                    }
                }
                if (csvPath != null && r == runs - 1) {
                    lastCsvRecords.clear();
                    for (String s : solvers) lastCsvRecords.addAll(solve(s, lp, maxIter, tol, true).history());
                }
            }

            for (int i = 0; i < k; i++) {
                System.out.printf(Locale.ROOT, "%-10s | %-10s | %10s | %13.3f | %4d/%-4d | %12.1e%n",
                        label, solvers.get(i), formatAvgConvIter(iterSum[i], conv[i]), median(times[i]),
                        conv[i], runs, maxDiff[i]);
                if (phases && (solvers.get(i).equals("basic_pd") || solvers.get(i).equals("mehrotra"))) {
                    phaseRows.add(phaseRows(label, solvers.get(i), stats[i], runs));
                }
            }
        }

        if (!phaseRows.isEmpty()) {
            System.out.println("\nPhase breakdown (mean per run)");
            String header = String.format("%-10s | %-9s | %-6s | %9s | %9s | %9s | %9s | %9s | %9s | %9s | %6s",
                    "Size", "Solver", "Unit", "Normal", "Cholesky", "Solve", "A*x", "A^T*y", "Other", "Total", "Iters");
            System.out.println(header);
            System.out.println("-".repeat(header.length()));
            phaseRows.forEach(System.out::println);
        }

        if (csvPath != null && !lastCsvRecords.isEmpty()) {
            Path out = Path.of(csvPath);
            SolverModels.writeCsv(out, lastCsvRecords);
            System.out.println("\nWrote final run trajectory to " + out.toAbsolutePath());
        }
    }

    /** Two table rows for one solver: milliseconds, then share of the total. */
    private static String phaseRows(String size, String solver, PhaseStats p, int runs) {
        long[] nanos = {p.normalMatrixNanos, p.choleskyNanos, p.solveNanos, p.matVecNanos,
                p.matTransposeVecNanos, p.otherNanos, p.totalNanos()};
        double total = Math.max(1.0, p.totalNanos());

        StringBuilder ms = new StringBuilder(String.format("%-10s | %-9s | %-6s", size, solver, "ms"));
        StringBuilder pct = new StringBuilder(String.format("%-10s | %-9s | %-6s", "", "", "%"));
        for (long t : nanos) {
            ms.append(String.format(Locale.ROOT, " | %9.1f", PhaseStats.nanosToMs(t) / runs));
            pct.append(String.format(Locale.ROOT, " | %9.1f", 100.0 * t / total));
        }
        ms.append(String.format(Locale.ROOT, " | %6.1f", (double) p.iterations / runs));
        pct.append(" |");
        return ms + System.lineSeparator() + pct;
    }

    private static Result solve(String solver, StandardLP lp, int maxIter, double tol, boolean history) {
        return switch (solver) {
            case "affine" -> KarmarkarAffineSolver.solveStandardForm(lp.A(), lp.b(), lp.c(), maxIter, tol, history);
            case "projective" -> KarmarkarProjectiveSolver.solve(lp.A(), lp.b(), lp.c(), maxIter, tol, history);
            case "basic_pd" -> PrimalDualLPSolver.solveBasicPD(lp.A(), lp.b(), lp.c(), maxIter, tol, history);
            case "mehrotra" -> PrimalDualLPSolver.solveMehrotra(lp.A(), lp.b(), lp.c(), maxIter, tol, history);
            default -> throw new IllegalArgumentException("Unknown solver: " + solver);
        };
    }

    private static double median(double[] values) {
        double[] sorted = values.clone();
        java.util.Arrays.sort(sorted);
        int mid = sorted.length / 2;
        return sorted.length % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2.0;
    }

    private static Set<String> parseSolvers(String solversArg) {
        Set<String> selected = new LinkedHashSet<>();
        for (String token : solversArg.split(",")) {
            String name = token.trim().toLowerCase(Locale.ROOT);
            if (!name.isEmpty()) {
                selected.add(name);
            }
        }
        return selected;
    }

    private static String formatAvgConvIter(long iterSum, int convCount) {
        return convCount == 0 ? "-" : String.format(Locale.ROOT, "%.1f", (double) iterSum / convCount);
    }

    private static String nextArg(String[] args, int index, String flag) {
        if (index >= args.length) {
            throw new IllegalArgumentException("Missing value for " + flag);
        }
        return args[index];
    }
}