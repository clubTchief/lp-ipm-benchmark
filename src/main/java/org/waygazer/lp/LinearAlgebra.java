package org.waygazer.lp;

import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import java.util.Arrays;
import java.util.stream.IntStream;

/**
 * Low-level dense linear algebra kernels accelerated with Java 25 Vector API (SIMD/AVX2).
 * Uses a 4x2 register-tiled micro-kernel to keep all live vectors inside 16 AVX2 YMM registers
 * with zero L1 stack spilling.
 */
public final class LinearAlgebra {

    private static final VectorSpecies<Double> SPECIES = DoubleVector.SPECIES_PREFERRED;
    private static final int WORKER_THREADS = Math.max(1, Integer.getInteger("tensor.threads", 2));

    private LinearAlgebra() {}

    /**
     * Packed, fused-scaling, cache-blocked, 4x2 register-tiled lower-triangle normal matrix:
     * M = (A * diag(d2)) * A^T + reg * I
     *
     * Register budget (AVX2, 16 YMM registers):
     *   - 8 accumulators (c00..c31)
     *   - 2 B vectors (b0, b1)
     *   - 1-2 live A vectors (reused and released immediately)
     * Total: ~11-12 live registers (zero register spill to L1 stack).
     */
    public static void computeNormalMatrixLower(double[] aRaw, double[] d2,
                                                double[] mRaw, int m, int n, double reg) {
        final int step = SPECIES.length();
        final int blockSize = 64;
        final int threads = (m >= 256) ? Math.min(WORKER_THREADS, m / blockSize) : 1;

        if (threads == 1) {
            fillNormalBlocksPacked4x2(aRaw, d2, mRaw, m, n, step, 0, m, reg);
            return;
        }
        // Equal-area split of the lower triangle; boundaries must stay multiples of blockSize
        IntStream.range(0, threads).parallel().forEach(t -> {
            int r0 = (int) Math.round(m * Math.sqrt((double) t / threads) / blockSize) * blockSize;
            int r1 = t == threads - 1 ? m
                    : (int) Math.round(m * Math.sqrt((double) (t + 1) / threads) / blockSize) * blockSize;
            fillNormalBlocksPacked4x2(aRaw, d2, mRaw, m, n, step, r0, r1, reg);
        });
    }

    private static void fillNormalBlocksPacked4x2(double[] aRaw, double[] d2, double[] mRaw,
                                                  int m, int n, int step,
                                                  int rowStart, int rowEnd, double reg) {
        final int blockI = 64;
        final int blockJ = 64;
        final int blockK = 64;

        // Tiny thread-local scratch buffers (32 KB each, L1/L2 resident)
        final double[] packA = new double[blockI * blockK];
        final double[] packB = new double[blockJ * blockK];

        for (int i0 = rowStart; i0 < rowEnd; i0 += blockI) {
            int iEnd = Math.min(i0 + blockI, rowEnd);
            int iLen = iEnd - i0;

            // Clear lower triangle of this row band once
            for (int i = i0; i < iEnd; i++) {
                Arrays.fill(mRaw, i * m, i * m + i + 1, 0.0);
            }

            for (int k0 = 0; k0 < n; k0 += blockK) {
                int kEnd = Math.min(k0 + blockK, n);
                int kLen = kEnd - k0;
                int kUpper = SPECIES.loopBound(kLen);

                // 1. Pack A[i0:iEnd, k0:kEnd] and fuse d2[k0:kEnd] scaling ONCE per (i0, k0)
                for (int ii = 0; ii < iLen; ii++) {
                    int srcOff = (i0 + ii) * n + k0;
                    int dstOff = ii * blockK;
                    int kk = 0;
                    for (; kk < kUpper; kk += step) {
                        DoubleVector va = DoubleVector.fromArray(SPECIES, aRaw, srcOff + kk);
                        DoubleVector vd = DoubleVector.fromArray(SPECIES, d2, k0 + kk);
                        va.mul(vd).intoArray(packA, dstOff + kk);
                    }
                    for (; kk < kLen; kk++) {
                        packA[dstOff + kk] = aRaw[srcOff + kk] * d2[k0 + kk];
                    }
                }

                // 2. Sweep only lower-triangle j-blocks (j0 < iEnd)
                for (int j0 = 0; j0 < iEnd; j0 += blockJ) {
                    int jEnd = Math.min(j0 + blockJ, iEnd);
                    int jLen = jEnd - j0;
                    boolean diagBlock = (j0 == i0);

                    // Pack B[j0:jEnd, k0:kEnd] contiguously (no scaling needed here)
                    for (int jj = 0; jj < jLen; jj++) {
                        System.arraycopy(aRaw, (j0 + jj) * n + k0, packB, jj * blockK, kLen);
                    }

                    int ii = 0;
                    // 3x3 register-tiled micro-kernel over contiguous packA & packB
                    // Register budget (AVX2, 16 YMM): 9 acc + 3 B + 1 A = 13 live regs (spill-free)
                    {
                        for (; ii + 2 < iLen; ii += 3) {
                            int pA0 = ii * blockK;
                            int pA1 = (ii + 1) * blockK;
                            int pA2 = (ii + 2) * blockK;

                            int mI0 = (i0 + ii) * m;
                            int mI1 = (i0 + ii + 1) * m;
                            int mI2 = (i0 + ii + 2) * m;

                            // On the diagonal block, the 3x3 tiles stop where all
                            // three rows are still inside the lower triangle
                            int full = diagBlock ? (ii + 1) / 3 * 3 : jLen;
                            int jj = 0;
                            for (; jj + 2 < full; jj += 3) {
                                int pB0 = jj * blockK;
                                int pB1 = (jj + 1) * blockK;
                                int pB2 = (jj + 2) * blockK;

                                DoubleVector c00 = DoubleVector.zero(SPECIES);
                                DoubleVector c01 = DoubleVector.zero(SPECIES);
                                DoubleVector c02 = DoubleVector.zero(SPECIES);
                                DoubleVector c10 = DoubleVector.zero(SPECIES);
                                DoubleVector c11 = DoubleVector.zero(SPECIES);
                                DoubleVector c12 = DoubleVector.zero(SPECIES);
                                DoubleVector c20 = DoubleVector.zero(SPECIES);
                                DoubleVector c21 = DoubleVector.zero(SPECIES);
                                DoubleVector c22 = DoubleVector.zero(SPECIES);

                                int kk = 0;
                                for (; kk < kUpper; kk += step) {
                                    DoubleVector b0 = DoubleVector.fromArray(SPECIES, packB, pB0 + kk);
                                    DoubleVector b1 = DoubleVector.fromArray(SPECIES, packB, pB1 + kk);
                                    DoubleVector b2 = DoubleVector.fromArray(SPECIES, packB, pB2 + kk);

                                    DoubleVector a = DoubleVector.fromArray(SPECIES, packA, pA0 + kk);
                                    c00 = a.fma(b0, c00);
                                    c01 = a.fma(b1, c01);
                                    c02 = a.fma(b2, c02);

                                    a = DoubleVector.fromArray(SPECIES, packA, pA1 + kk);
                                    c10 = a.fma(b0, c10);
                                    c11 = a.fma(b1, c11);
                                    c12 = a.fma(b2, c12);

                                    a = DoubleVector.fromArray(SPECIES, packA, pA2 + kk);
                                    c20 = a.fma(b0, c20);
                                    c21 = a.fma(b1, c21);
                                    c22 = a.fma(b2, c22);
                                }

                                double s00 = c00.reduceLanes(VectorOperators.ADD);
                                double s01 = c01.reduceLanes(VectorOperators.ADD);
                                double s02 = c02.reduceLanes(VectorOperators.ADD);
                                double s10 = c10.reduceLanes(VectorOperators.ADD);
                                double s11 = c11.reduceLanes(VectorOperators.ADD);
                                double s12 = c12.reduceLanes(VectorOperators.ADD);
                                double s20 = c20.reduceLanes(VectorOperators.ADD);
                                double s21 = c21.reduceLanes(VectorOperators.ADD);
                                double s22 = c22.reduceLanes(VectorOperators.ADD);

                                for (; kk < kLen; kk++) {
                                    double b0s = packB[pB0 + kk];
                                    double b1s = packB[pB1 + kk];
                                    double b2s = packB[pB2 + kk];
                                    double a0s = packA[pA0 + kk];
                                    double a1s = packA[pA1 + kk];
                                    double a2s = packA[pA2 + kk];
                                    s00 += a0s * b0s; s01 += a0s * b1s; s02 += a0s * b2s;
                                    s10 += a1s * b0s; s11 += a1s * b1s; s12 += a1s * b2s;
                                    s20 += a2s * b0s; s21 += a2s * b1s; s22 += a2s * b2s;
                                }

                                int col = j0 + jj;
                                mRaw[mI0 + col] += s00; mRaw[mI0 + col + 1] += s01; mRaw[mI0 + col + 2] += s02;
                                mRaw[mI1 + col] += s10; mRaw[mI1 + col + 1] += s11; mRaw[mI1 + col + 2] += s12;
                                mRaw[mI2 + col] += s20; mRaw[mI2 + col + 1] += s21; mRaw[mI2 + col + 2] += s22;
                            }

                            if (diagBlock) {
                                for (int r = 0; r < 3; r++) {
                                    for (int col = jj; col <= ii + r; col++) {
                                        mRaw[(i0 + ii + r) * m + j0 + col] +=
                                                dotAt(packA, (ii + r) * blockK, packB, col * blockK, kLen);
                                    }
                                }
                                continue;
                            }

                            // Trailing 1-2 columns for this 3-row band
                            for (; jj < jLen; jj++) {
                                int pB = jj * blockK;
                                DoubleVector c0 = DoubleVector.zero(SPECIES);
                                DoubleVector c1 = DoubleVector.zero(SPECIES);
                                DoubleVector c2 = DoubleVector.zero(SPECIES);

                                int kk = 0;
                                for (; kk < kUpper; kk += step) {
                                    DoubleVector b = DoubleVector.fromArray(SPECIES, packB, pB + kk);
                                    c0 = DoubleVector.fromArray(SPECIES, packA, pA0 + kk).fma(b, c0);
                                    c1 = DoubleVector.fromArray(SPECIES, packA, pA1 + kk).fma(b, c1);
                                    c2 = DoubleVector.fromArray(SPECIES, packA, pA2 + kk).fma(b, c2);
                                }
                                double s0 = c0.reduceLanes(VectorOperators.ADD);
                                double s1 = c1.reduceLanes(VectorOperators.ADD);
                                double s2 = c2.reduceLanes(VectorOperators.ADD);
                                for (; kk < kLen; kk++) {
                                    double b = packB[pB + kk];
                                    s0 += packA[pA0 + kk] * b;
                                    s1 += packA[pA1 + kk] * b;
                                    s2 += packA[pA2 + kk] * b;
                                }
                                int col = j0 + jj;
                                mRaw[mI0 + col] += s0;
                                mRaw[mI1 + col] += s1;
                                mRaw[mI2 + col] += s2;
                            }
                        }
                    }

                    // Diagonal block (or remaining 1-3 trailing rows)
                    for (; ii < iLen; ii++) {
                        int pA = ii * blockK;
                        int mI = (i0 + ii) * m;
                        int colLimit = diagBlock ? (ii + 1) : jLen;
                        for (int jj = 0; jj < colLimit; jj++) {
                            mRaw[mI + j0 + jj] += dotAt(packA, pA, packB, jj * blockK, kLen);
                        }
                    }
                }
            }

            // Add diagonal regularization once per row
            for (int i = i0; i < iEnd; i++) {
                mRaw[i * m + i] += reg;
            }
        }
    }

    private static double dotAt(double[] a, int aOff, double[] b, int bOff, int len) {
        DoubleVector acc = DoubleVector.zero(SPECIES);
        int k = 0;
        for (; k < SPECIES.loopBound(len); k += SPECIES.length()) {
            acc = DoubleVector.fromArray(SPECIES, a, aOff + k)
                    .fma(DoubleVector.fromArray(SPECIES, b, bOff + k), acc);
        }
        double sum = acc.reduceLanes(VectorOperators.ADD);
        for (; k < len; k++) sum += a[aOff + k] * b[bOff + k];
        return sum;
    }

    /**
     * Factors M, adding a growing diagonal shift (relative to the largest diagonal
     * entry) if a pivot fails. Modifies the diagonal of M when it has to shift.
     * Returns false if no shift makes the factorization succeed.
     */
    public static boolean factorRegularized(double[] M, double[] L, int m) {
        double maxDiag = 0.0;
        for (int i = 0; i < m; i++) maxDiag = Math.max(maxDiag, M[i * m + i]);
        double shift = 1e-14 * Math.max(maxDiag, 1.0);
        for (int attempt = 0; attempt < 6; attempt++) {
            if (factorCholeskyFlat(M, L, m)) return true;
            for (int i = 0; i < m; i++) M[i * m + i] += shift;
            shift *= 100.0;
        }
        return false;
    }

    /**
     * Right-looking blocked, vectorized, and parallel Cholesky factorization:
     * M = L * L^T (reads only the lower triangle of M).
     * Returns false on a non-positive or non-finite pivot.
     */
    public static boolean factorCholeskyFlat(double[] M, double[] L, int m) {
        final int step = SPECIES.length();
        for (int i = 0; i < m; i++) {
            System.arraycopy(M, i * m, L, i * m, i + 1);
        }

        final int blockSize = 64;
        final int threads = (m >= 256) ? WORKER_THREADS : 1;

        for (int p = 0; p < m; p += blockSize) {
            int pEnd = Math.min(p + blockSize, m);

            // 1. Factor diagonal block L[p:pEnd, p:pEnd]
            for (int i = p; i < pEnd; i++) {
                int rowI = i * m;
                for (int j = p; j <= i; j++) {
                    int rowJ = j * m;
                    double sum = 0.0;
                    for (int k = p; k < j; k++) {
                        sum += L[rowI + k] * L[rowJ + k];
                    }
                    if (i == j) {
                        double pivot = L[rowI + i] - sum;
                        if (!(pivot > 0.0) || pivot == Double.POSITIVE_INFINITY) return false;
                        L[rowI + i] = Math.sqrt(pivot);
                    } else {
                        L[rowI + j] = (L[rowI + j] - sum) / L[rowJ + j];
                    }
                }
            }

            if (pEnd >= m) break;

            final int pStart = p;
            final int pStop = pEnd;

            // 2. Panel solve: SIMD-vectorized, parallelized only on large panels (>= 512 rows)
            if (threads == 1 || (m - pStop) < 512) {
                solvePanelRows(L, m, pStart, pStop, pStop, m, step);
            } else {
                int mid = pStop + (m - pStop) / 2;
                IntStream.range(0, 2).parallel().forEach(tid -> {
                    int r0 = (tid == 0) ? pStop : mid;
                    int r1 = (tid == 0) ? mid : m;
                    solvePanelRows(L, m, pStart, pStop, r0, r1, step);
                });
            }

            // 3. Trailing submatrix update (SIMD + parallel across rows when >= 256 rows)
            if (threads == 1 || (m - pStop) < 256) {
                updateTrailingRows(L, m, pStart, pStop, pStop, m, step);
            } else {
                // Row cost grows with i, so split by triangle area rather than row count
                int mid = pStop + (int) Math.round((m - pStop) * Math.sqrt(0.5));
                IntStream.range(0, 2).parallel().forEach(tid -> {
                    int r0 = (tid == 0) ? pStop : mid;
                    int r1 = (tid == 0) ? mid : m;
                    updateTrailingRows(L, m, pStart, pStop, r0, r1, step);
                });
            }
        }
        return true;
    }

    private static void solvePanelRows(double[] L, int m, int pStart, int pStop,
                                       int rowStart, int rowEnd, int step) {
        for (int i = rowStart; i < rowEnd; i++) {
            int rowI = i * m;
            for (int j = pStart; j < pStop; j++) {
                int rowJ = j * m;
                int len = j - pStart;
                int upper = pStart + SPECIES.loopBound(len);
                DoubleVector acc = DoubleVector.zero(SPECIES);
                int k = pStart;
                for (; k < upper; k += step) {
                    acc = DoubleVector.fromArray(SPECIES, L, rowI + k)
                            .fma(DoubleVector.fromArray(SPECIES, L, rowJ + k), acc);
                }
                double sum = acc.reduceLanes(VectorOperators.ADD);
                for (; k < j; k++) {
                    sum += L[rowI + k] * L[rowJ + k];
                }
                L[rowI + j] = (L[rowI + j] - sum) / L[rowJ + j];
            }
        }
    }

    private static void updateTrailingRows(double[] L, int m, int pStart, int pStop,
                                           int rowStart, int rowEnd, int step) {
        int pb = pStop - pStart;
        int upper = pStart + SPECIES.loopBound(pb);
        for (int i = rowStart; i < rowEnd; i++) {
            int rowI = i * m;
            for (int j = pStop; j <= i; j++) {
                int rowJ = j * m;
                DoubleVector acc = DoubleVector.zero(SPECIES);
                int k = pStart;
                for (; k < upper; k += step) {
                    DoubleVector li = DoubleVector.fromArray(SPECIES, L, rowI + k);
                    DoubleVector lj = DoubleVector.fromArray(SPECIES, L, rowJ + k);
                    acc = li.fma(lj, acc);
                }
                double sum = acc.reduceLanes(VectorOperators.ADD);
                for (; k < pStop; k++) {
                    sum += L[rowI + k] * L[rowJ + k];
                }
                L[rowI + j] -= sum;
            }
        }
    }

    /**
     * Solves L * L^T * out = b using vectorized forward and
     * backward substitution.
     */
    public static void solveWithFactorFlat(double[] L, double[] b, double[] z, double[] out, int m) {
        int step = SPECIES.length();
        // Forward substitution: L * z = b (contiguous row dot product)
        for (int i = 0; i < m; i++) {
            int rowI = i * m;
            int upper = SPECIES.loopBound(i);
            DoubleVector acc = DoubleVector.zero(SPECIES);

            int k = 0;
            for (; k < upper; k += step) {
                DoubleVector li = DoubleVector.fromArray(SPECIES, L, rowI + k);
                DoubleVector vk = DoubleVector.fromArray(SPECIES, z, k);
                acc = li.fma(vk, acc);
            }

            double sum = acc.reduceLanes(VectorOperators.ADD);
            for (; k < i; k++) {
                sum += L[rowI + k] * z[k];
            }
            z[i] = (b[i] - sum) / L[rowI + i];
        }

        // Backward substitution: L^T * out = z, updating by rows of L (contiguous)
        System.arraycopy(z, 0, out, 0, m);
        for (int i = m - 1; i >= 0; i--) {
            int rowI = i * m;
            out[i] /= L[rowI + i];
            DoubleVector vx = DoubleVector.broadcast(SPECIES, -out[i]);
            int k = 0;
            for (; k < SPECIES.loopBound(i); k += step) {
                DoubleVector.fromArray(SPECIES, L, rowI + k)
                        .fma(vx, DoubleVector.fromArray(SPECIES, out, k))
                        .intoArray(out, k);
            }
            for (; k < i; k++) out[k] -= L[rowI + k] * out[i];
        }
    }

    public static double dot(double[] a, double[] b) {
        int n = a.length;
        int step = SPECIES.length();
        int upper = SPECIES.loopBound(n);
        DoubleVector acc = DoubleVector.zero(SPECIES);
        int i = 0;
        for (; i < upper; i += step) {
            DoubleVector va = DoubleVector.fromArray(SPECIES, a, i);
            DoubleVector vb = DoubleVector.fromArray(SPECIES, b, i);
            acc = va.fma(vb, acc);
        }
        double sum = acc.reduceLanes(VectorOperators.ADD);
        for (; i < n; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    public static double norm2(double[] a) {
        return Math.sqrt(dot(a, a));
    }

    public static double maxStepRaw(double[] v, double[] dv) {
        double alpha = Double.POSITIVE_INFINITY;
        for (int i = 0; i < v.length; i++) {
            if (dv[i] < 0.0) {
                double ratio = -v[i] / dv[i];
                if (ratio < alpha) {
                    alpha = ratio;
                }
            }
        }
        return alpha;
    }

    public static double[] matVec(double[][] A, double[] x) {
        int m = A.length;
        double[] out = new double[m];
        for (int i = 0; i < m; i++) {
            out[i] = dot(A[i], x);
        }
        return out;
    }

    public static double[] matTransposeVec(double[][] A, double[] y) {
        int m = A.length;
        int n = A[0].length;
        double[] out = new double[n];
        for (int i = 0; i < m; i++) {
            double yi = y[i];
            if (yi == 0.0) continue;
            double[] row = A[i];
            for (int j = 0; j < n; j++) {
                out[j] += row[j] * yi;
            }
        }
        return out;
    }
}