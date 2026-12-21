# LP Interior-Point Methods Benchmark

Java solvers for standard-form linear programs, using the Vector API:

- karmarkar: primal affine scaling with Big-M
- basic_pd: primal-dual path following
- mehrotra: predictor-corrector

## Run

    mvn compile exec:exec

## Results (median ms, 5 runs, i3-10110U)

| Size      | karmarkar | basic_pd | mehrotra |
|-----------|-----------|----------|----------|
| 200x600   | 66        | 47       | 32       |
| 500x1500  | 1058      | 943      | 533      |
| 1000x3000 | 8507      | 7115     | 4682     |
