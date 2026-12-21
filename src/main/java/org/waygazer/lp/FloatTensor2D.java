package org.waygazer.lp;

import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Consumer;
import java.util.function.IntConsumer;

/**
 * Contiguous row-major 2D float32 matrix accelerated with the Java SIMD Vector API.
 *
 * <p>Matrix-matrix multiply uses the "shared packed B" scheme:
 * B is repacked once into contiguous column panels (in parallel), then every thread
 * multiplies its own band of rows of A against the same read-only packed B using a
 * 4 x 2-vector register-blocked micro-kernel.
 *
 * <p>Run with: --add-modules jdk.incubator.vector
 * <br>Tunables (JVM properties): -Dtensor.threads=2 -Dtensor.mc=128 -Dtensor.kc=256
 */
public final class FloatTensor2D {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_PREFERRED;
    private static final int LANES = SPECIES.length();

    // ---- matMul configuration ----
    /** Micro-kernel rows (register block height). */
    private static final int MR = 4;
    /** Micro-kernel columns = packed panel width (2 vectors): 16 floats on AVX2. */
    private static final int NR = 2 * LANES;
    /** Rows of A per block (multiple of MR). A block = MC x KC floats, targets L2. */
    private static final int MC = Math.max(MR, Integer.getInteger("tensor.mc", 128) / MR * MR);
    /** Depth per block. One packed panel slice = KC x NR floats (16 KB on AVX2), targets L1. */
    private static final int KC = Math.max(1, Integer.getInteger("tensor.kc", 256));
    /** Worker count. Default 2 = physical cores on an i3-10110U. */
    private static final int THREADS = Math.max(1, Integer.getInteger("tensor.threads", 2));

    /**
     * Worker pool, created lazily on the first parallel call so that users of the
     * matrix-vector kernels never pay for it. The caller runs part 0 itself, so the
     * pool only needs THREADS - 1 workers (parts > 1 implies THREADS > 1).
     */
    private static final class PoolHolder {
        static final ExecutorService POOL = Executors.newFixedThreadPool(THREADS - 1, r -> {
            Thread t = new Thread(r, "float-tensor-matmul");
            t.setDaemon(true);
            return t;
        });
    }

    /** Test hook: when non-null, every parallel part reports the thread that ran it. */
    static volatile Consumer<Thread> partObserver = null;

    /** Test hook: the thread count this JVM was configured with. */
    static int configuredThreads() {
        return THREADS;
    }

    private final int rows;
    private final int cols;
    private final float[] data;

    public FloatTensor2D(int rows, int cols) {
        if (rows <= 0 || cols <= 0) {
            throw new IllegalArgumentException("Dimensions must be positive: " + rows + "x" + cols);
        }
        this.rows = rows;
        this.cols = cols;
        this.data = new float[rows * cols];
    }

    public int rows() { return rows; }
    public int cols() { return cols; }
    public float[] raw() { return data; }

    public float get(int r, int c) {
        return data[r * cols + c];
    }

    public void set(int r, int c, float value) {
        data[r * cols + c] = value;
    }

    public void fill(float value) {
        Arrays.fill(data, value);
    }

    /** Bulk-loads little-endian float32 weights from a binary checkpoint buffer. */
    public void loadFromLittleEndianBytes(byte[] bytes, int byteOffset) {
        int expectedBytes = data.length * Float.BYTES;
        if (bytes.length - byteOffset < expectedBytes) {
            throw new IllegalArgumentException(
                    "Buffer too small: need " + expectedBytes + " bytes for " + rows + "x" + cols);
        }
        ByteBuffer.wrap(bytes, byteOffset, expectedBytes)
                .order(ByteOrder.LITTLE_ENDIAN)
                .asFloatBuffer()
                .get(data);
    }

    // =====================================================================
    // Matrix-vector operations (unchanged)
    // =====================================================================

    /** SIMD dot-product per row: out = W * x + b. */
    public void matVecAdd(float[] x, float[] bias, float[] out) {
        int upperBound = SPECIES.loopBound(cols);
        int step = SPECIES.length();

        for (int r = 0; r < rows; r++) {
            int rowOffset = r * cols;
            FloatVector acc = FloatVector.zero(SPECIES);

            int c = 0;
            for (; c < upperBound; c += step) {
                FloatVector vw = FloatVector.fromArray(SPECIES, data, rowOffset + c);
                FloatVector vx = FloatVector.fromArray(SPECIES, x, c);
                acc = vw.fma(vx, acc);
            }

            float sum = (bias != null ? bias[r] : 0.0f) + acc.reduceLanes(VectorOperators.ADD);
            for (; c < cols; c++) {
                sum += data[rowOffset + c] * x[c];
            }
            out[r] = sum;
        }
    }

    /** SIMD saxpy accumulation: out = W^T * delta. */
    public void transposeMatVec(float[] delta, float[] out) {
        Arrays.fill(out, 0.0f);
        int upperBound = SPECIES.loopBound(cols);
        int step = SPECIES.length();

        for (int r = 0; r < rows; r++) {
            float d = delta[r];
            if (d == 0.0f) continue;

            int rowOffset = r * cols;
            FloatVector vd = FloatVector.broadcast(SPECIES, d);

            int c = 0;
            for (; c < upperBound; c += step) {
                FloatVector vw = FloatVector.fromArray(SPECIES, data, rowOffset + c);
                FloatVector vOut = FloatVector.fromArray(SPECIES, out, c);
                vw.fma(vd, vOut).intoArray(out, c);
            }
            for (; c < cols; c++) {
                out[c] += d * data[rowOffset + c];
            }
        }
    }

    /** SIMD rank-1 outer product update: this += delta (rows) (x) x (cols). */
    public void addOuterProduct(float[] delta, float[] x) {
        int upperBound = SPECIES.loopBound(cols);
        int step = SPECIES.length();

        for (int r = 0; r < rows; r++) {
            float d = delta[r];
            if (d == 0.0f) continue;

            int rowOffset = r * cols;
            FloatVector vd = FloatVector.broadcast(SPECIES, d);

            int c = 0;
            for (; c < upperBound; c += step) {
                FloatVector vx = FloatVector.fromArray(SPECIES, x, c);
                FloatVector vw = FloatVector.fromArray(SPECIES, data, rowOffset + c);
                vx.fma(vd, vw).intoArray(data, rowOffset + c);
            }
            for (; c < cols; c++) {
                data[rowOffset + c] += d * x[c];
            }
        }
    }

    // =====================================================================
    // Matrix-matrix multiply: shared packed B, row-band parallel
    // =====================================================================

    /**
     * A snapshot of a (k x n) matrix B repacked for the micro-kernel.
     *
     * <p>Full-width columns are stored as panels of NR columns: panel jp holds, for each
     * depth p, NR contiguous floats (B[p][jp*NR .. jp*NR+NR-1]). The leftover
     * n mod NR columns are kept in a small row-major tail. It is read-only after
     * construction, so any number of threads may share it. It does NOT track later
     * changes to the source tensor: call pack() again after updating weights
     * (including after loadFromLittleEndianBytes).
     */
    public static final class PackedB {
        private final int k;
        private final int n;
        private final int panels;
        private final int tailCols;
        private final float[] panelData;
        private final float[] tail;

        private PackedB(int k, int n, int panels, int tailCols, float[] panelData, float[] tail) {
            this.k = k;
            this.n = n;
            this.panels = panels;
            this.tailCols = tailCols;
            this.panelData = panelData;
            this.tail = tail;
        }

        public int rows() { return k; }
        public int cols() { return n; }
    }

    /** Packs this matrix for use as the right-hand operand of matMul. Reusable across calls. */
    public PackedB pack() {
        final int k = rows, n = cols;
        final int panels = n / NR;
        final int tailCols = n - panels * NR;
        final float[] packed = new float[panels * k * NR];
        final float[] tail = new float[k * tailCols];

        int parts = (THREADS > 1 && panels >= 2 * THREADS) ? THREADS : 1;
        final int per = (panels + parts - 1) / parts;

        runParallel(parts, id -> {
            int p0 = id * per, p1 = Math.min(panels, p0 + per);
            for (int jp = p0; jp < p1; jp++) {
                int base = jp * k * NR;
                int src = jp * NR;
                for (int p = 0; p < k; p++) {
                    System.arraycopy(data, p * n + src, packed, base + p * NR, NR);
                }
            }
        });

        if (tailCols > 0) {
            int src = panels * NR;
            for (int p = 0; p < k; p++) {
                System.arraycopy(data, p * n + src, tail, p * tailCols, tailCols);
            }
        }
        return new PackedB(k, n, panels, tailCols, packed, tail);
    }

    /** Returns this (m x k) times b (k x n) as a new (m x n) matrix. */
    public FloatTensor2D matMul(FloatTensor2D b) {
        FloatTensor2D c = new FloatTensor2D(rows, b.cols);
        matMul(b, c);
        return c;
    }

    /** C = this * B. Packs B on every call; prefer matMul(PackedB, ...) when B is reused. */
    public void matMul(FloatTensor2D b, FloatTensor2D c) {
        matMul(b.pack(), c);
    }

    /** Returns this (m x k) times packed B (k x n) as a new (m x n) matrix. */
    public FloatTensor2D matMul(PackedB pb) {
        FloatTensor2D c = new FloatTensor2D(rows, pb.n);
        matMul(pb, c);
        return c;
    }

    /**
     * C = this * B, with B already packed. Rows of C are split into disjoint bands, one per
     * thread; each band reads its own rows of A plus the shared packed B and writes only its
     * own rows of C, so no locks are needed. C must not alias this.
     */
    public void matMul(PackedB pb, FloatTensor2D c) {
        if (cols != pb.k || c.rows != rows || c.cols != pb.n) {
            throw new IllegalArgumentException(
                "Shape mismatch: " + rows + "x" + cols + " * " + pb.k + "x" + pb.n
                + " -> " + c.rows + "x" + c.cols);
        }
        if (c == this) {
            throw new IllegalArgumentException("Output must not alias the left operand");
        }

        final int m = rows;
        int band = m;
        int parts = 1;
        if (THREADS > 1 && m >= 2 * MR * THREADS) {
            // Band height is a multiple of MR so only the last band has ragged rows.
            band = ((m + THREADS - 1) / THREADS + MR - 1) / MR * MR;
            parts = (m + band - 1) / band;
        }
        final int bandRows = band;

        runParallel(parts, id -> {
            int r0 = id * bandRows;
            matMulRows(pb, c, r0, Math.min(m, r0 + bandRows));
        });
    }

    /** Computes rows [rowStart, rowEnd) of C. Zeroes only its own rows. */
    private void matMulRows(PackedB pb, FloatTensor2D c, int rowStart, int rowEnd) {
        final int k = cols, n = pb.n;
        Arrays.fill(c.data, rowStart * n, rowEnd * n, 0.0f);

        for (int pc = 0; pc < k; pc += KC) {
            int pn = Math.min(KC, k - pc);
            for (int ic = rowStart; ic < rowEnd; ic += MC) {
                int blockEnd = Math.min(ic + MC, rowEnd);
                int tiles = (blockEnd - ic) / MR;

                // Panel outer, row tile inner: the KC x NR panel slice stays in L1
                // while the MC x KC block of A is streamed from L2.
                for (int jp = 0; jp < pb.panels; jp++) {
                    int bo = jp * k * NR + pc * NR;
                    int j = jp * NR;
                    for (int t = 0; t < tiles; t++) {
                        micro4x2(pb.panelData, bo, c.data, n, ic + t * MR, j, pc, pn);
                    }
                }

                int done = ic + tiles * MR;
                if (done < blockEnd) {
                    leftoverRows(pb, c, done, blockEnd, pc, pc + pn);
                }
            }
        }

        if (pb.tailCols > 0) {
            tailColumns(pb, c, rowStart, rowEnd);
        }
    }

    /**
     * 4 x (2 vectors) register tile: 8 accumulators + 2 B vectors + 1 broadcast = 11 vector
     * registers (fits AVX2's 16). Reads B contiguously from the packed panel.
     */
    private void micro4x2(float[] pbData, int bo, float[] cd, int n,
                          int i, int j, int p0, int pn) {
        final int L = LANES;
        final int k = cols;
        final float[] a = data;

        int c0 = i * n + j, c1 = c0 + n, c2 = c1 + n, c3 = c2 + n;
        FloatVector c00 = FloatVector.fromArray(SPECIES, cd, c0), c01 = FloatVector.fromArray(SPECIES, cd, c0 + L);
        FloatVector c10 = FloatVector.fromArray(SPECIES, cd, c1), c11 = FloatVector.fromArray(SPECIES, cd, c1 + L);
        FloatVector c20 = FloatVector.fromArray(SPECIES, cd, c2), c21 = FloatVector.fromArray(SPECIES, cd, c2 + L);
        FloatVector c30 = FloatVector.fromArray(SPECIES, cd, c3), c31 = FloatVector.fromArray(SPECIES, cd, c3 + L);

        int a0 = i * k + p0, a1 = a0 + k, a2 = a1 + k, a3 = a2 + k;

        for (int p = 0; p < pn; p++, bo += NR) {
            FloatVector vb0 = FloatVector.fromArray(SPECIES, pbData, bo);
            FloatVector vb1 = FloatVector.fromArray(SPECIES, pbData, bo + L);

            FloatVector va = FloatVector.broadcast(SPECIES, a[a0 + p]);
            c00 = vb0.fma(va, c00); c01 = vb1.fma(va, c01);
            va = FloatVector.broadcast(SPECIES, a[a1 + p]);
            c10 = vb0.fma(va, c10); c11 = vb1.fma(va, c11);
            va = FloatVector.broadcast(SPECIES, a[a2 + p]);
            c20 = vb0.fma(va, c20); c21 = vb1.fma(va, c21);
            va = FloatVector.broadcast(SPECIES, a[a3 + p]);
            c30 = vb0.fma(va, c30); c31 = vb1.fma(va, c31);
        }

        c00.intoArray(cd, c0); c01.intoArray(cd, c0 + L);
        c10.intoArray(cd, c1); c11.intoArray(cd, c1 + L);
        c20.intoArray(cd, c2); c21.intoArray(cd, c2 + L);
        c30.intoArray(cd, c3); c31.intoArray(cd, c3 + L);
    }

    /** Scalar path for the (fewer than MR) rows left at the end of a band, full-width columns only. */
    private void leftoverRows(PackedB pb, FloatTensor2D c, int i0, int i1, int p0, int p1) {
        final int k = cols, n = pb.n;
        for (int i = i0; i < i1; i++) {
            for (int jp = 0; jp < pb.panels; jp++) {
                int base = jp * k * NR;
                int cOff = i * n + jp * NR;
                for (int p = p0; p < p1; p++) {
                    float av = data[i * k + p];
                    int bo = base + p * NR;
                    for (int t = 0; t < NR; t++) {
                        c.data[cOff + t] += av * pb.panelData[bo + t];
                    }
                }
            }
        }
    }

    /** Scalar path for the n mod NR trailing columns, for all rows of the band. */
    private void tailColumns(PackedB pb, FloatTensor2D c, int rowStart, int rowEnd) {
        final int k = cols, n = pb.n, tc = pb.tailCols, off = pb.panels * NR;
        for (int i = rowStart; i < rowEnd; i++) {
            for (int p = 0; p < k; p++) {
                float av = data[i * k + p];
                int to = p * tc;
                int cOff = i * n + off;
                for (int t = 0; t < tc; t++) {
                    c.data[cOff + t] += av * pb.tail[to + t];
                }
            }
        }
    }

    /**
     * Runs task(0..parts-1): part 0 on the calling thread, the rest on the pool, then waits
     * for all of them. Returning acts as a barrier, so a later phase sees every write.
     */
    private static void runParallel(int parts, IntConsumer rawTask) {
        final Consumer<Thread> observer = partObserver;
        final IntConsumer task = observer == null ? rawTask : id -> {
            observer.accept(Thread.currentThread());
            rawTask.accept(id);
        };
        if (parts <= 1) {
            for (int id = 0; id < parts; id++) task.accept(id);
            return;
        }
        List<Future<?>> pending = new ArrayList<>(parts - 1);
        for (int id = 1; id < parts; id++) {
            final int part = id;
            pending.add(PoolHolder.POOL.submit(() -> task.accept(part)));
        }
        task.accept(0);
        for (Future<?> f : pending) {
            try {
                f.get();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new RuntimeException("matMul interrupted", e);
            } catch (ExecutionException e) {
                throw new RuntimeException(e.getCause());
            }
        }
    }
}