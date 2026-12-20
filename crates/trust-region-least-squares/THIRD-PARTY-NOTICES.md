# Third-Party Notices

`trust-region-least-squares` is licensed under the MIT License, reproduced in
`LICENSE`.

The trust-region iteration, robust loss functions, and finite-difference
machinery are Rust ports of the corresponding SciPy algorithms. The source
documentation identifies the mirrored routines and differences. SciPy's full
BSD 3-Clause terms are reproduced in `SCIPY-LICENSE.txt`.

Bounded-variable least squares follows SciPy 1.18.0's `bvls.py` and
`lsq_linear.py`. The non-negative solver follows its Lawson–Hanson
implementation in `scipy/optimize/src/nnls.c`. Two non-negative
least-squares fixture cases use the matrices in `scipy/optimize/_nnls.py`.

Reference BLAS and LAPACK 3.12.1 provide the thin-SVD and reduction algorithms
in `NetlibNumerics`. The Modified BSD 3-Clause terms are reproduced in
`NETLIB-LICENSE.txt`.
