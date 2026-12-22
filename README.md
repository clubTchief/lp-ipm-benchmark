# LP Interior-Point Methods Benchmark

Java solvers for dense standard-form linear programs

    min c^T x   subject to   A x = b,  x >= 0

built on the Vector API (`jdk.incubator.vector`), with cache-blocked, register-tiled kernels.
A full write-up is in `LP_IPM_Benchmark_Study.docx`.

## Solvers

| Name | Method |
|---|---|
| `affine` | Primal affine scaling (Dikin) with a Big-M artificial variable |
| `projective` | Karmarkar's projective algorithm with Todd-Burrell lower bounds |
| `basic_pd` | Primal-dual path following (fixed centering) |
| `mehrotra` | Mehrotra predictor-corrector |

All four share one normal-matrix kernel and one blocked Cholesky factorization.
Results carry a status: optimal, unbounded, stalled, iteration limit or numerical failure.

## Build and run

    mvn compile
    mvn test

Run the benchmark (PowerShell, after `mvn compile` and writing the classpath to `cp.txt`):

    java --add-modules jdk.incubator.vector "-Dtensor.threads=2" -cp "target\classes;$(Get-Content cp.txt)" org.waygazer.lp.BenchmarkCli --sizes 1000x3000 --solvers affine,basic_pd,mehrotra --runs 3 --warmup 2 --phases

`mvn exec:exec` also works, but the POM runs it with one thread.

### Options

| Flag | Meaning |
|---|---|
| `--sizes` | Comma-separated `mxn` sizes (default `20x60,50x150,100x300`) |
| `--solvers` | `affine`, `projective`, `basic_pd`, `mehrotra` |
| `--runs`, `--warmup` | Timed runs per size, and warmup runs before timing |
| `--tol`, `--max-iter` | Convergence tolerance and iteration cap |
| `--phases` | Per-phase timing table for `basic_pd` and `mehrotra` |
| `--csv <path>` | Trajectory of the final run, solved again without timing |

### System properties

| Property | Default | Meaning |
|---|---|---|
| `tensor.threads` | 2 | Worker threads for the parallel kernels |
| `normal.blockK` | 64 | Columns of A per packed block in the normal-matrix kernel |
| `normal.packOnce` | true | Pack each block once (`false` restores the older loop order) |

## Example result

1000x3000, Intel Core i3-10110U, 2 threads, mean of 3 runs, after the 3x3 Cholesky update:

| Solver | Normal matrix | Cholesky | Other | Total |
|---|---|---|---|---|
| `basic_pd` | 4514 ms | 726 ms | 211 ms | 5452 ms |
| `mehrotra` | 2583 ms | 416 ms | 190 ms | 3190 ms |

Run-to-run variation on a laptop is large (about 20% for identical code), so repeat runs
and alternate builds before trusting a small difference.
