package org.waygazer.lp;

import java.util.Locale;

public final class PhaseStats {
    public long normalMatrixNanos;
    public long choleskyNanos;
    public long solveNanos;
    public long matVecNanos;
    public long matTransposeVecNanos;
    public long otherNanos;
    public int iterations;

    public void reset() {
        normalMatrixNanos = 0L;
        choleskyNanos = 0L;
        solveNanos = 0L;
        matVecNanos = 0L;
        matTransposeVecNanos = 0L;
        otherNanos = 0L;
        iterations = 0;
    }

    public void addFrom(PhaseStats other) {
        this.normalMatrixNanos += other.normalMatrixNanos;
        this.choleskyNanos += other.choleskyNanos;
        this.solveNanos += other.solveNanos;
        this.matVecNanos += other.matVecNanos;
        this.matTransposeVecNanos += other.matTransposeVecNanos;
        this.otherNanos += other.otherNanos;
        this.iterations += other.iterations;
    }

    public long totalNanos() {
        return normalMatrixNanos + choleskyNanos + solveNanos
                + matVecNanos + matTransposeVecNanos + otherNanos;
    }

    public String formatBreakdown() {
        long total = totalNanos();
        double denom = Math.max(1.0, (double) total);
        return String.format(
                Locale.ROOT,
                "normal=%.1fms (%.1f%%) | chol=%.1fms (%.1f%%) | solve=%.1fms (%.1f%%) | mv=%.1fms (%.1f%%) | mtv=%.1fms (%.1f%%) | other=%.1fms (%.1f%%) | iters=%d",
                normalMatrixNanos / 1_000_000.0, 100.0 * normalMatrixNanos / denom,
                choleskyNanos / 1_000_000.0, 100.0 * choleskyNanos / denom,
                solveNanos / 1_000_000.0, 100.0 * solveNanos / denom,
                matVecNanos / 1_000_000.0, 100.0 * matVecNanos / denom,
                matTransposeVecNanos / 1_000_000.0, 100.0 * matTransposeVecNanos / denom,
                otherNanos / 1_000_000.0, 100.0 * otherNanos / denom,
                iterations
        );
    }

    public static double nanosToMs(long nanos) {
        return nanos / 1_000_000.0;
    }
}