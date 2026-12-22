# HHL inside a classical solver

Can a few HHL solves take over part of a classical solver's work? Here HHL runs
inside a Krylov solver, whose cost is products with the matrix A, and we count
how many HHL runs each saved product costs.

**On the 13 networks tested, HHL does not pay off.** It saves products, but too
few per run. In small steps, for IEEE 118 unless another network is named (from
[krylov_networks.csv](../benchmarks/krylov/krylov_networks.csv) and
[first_design_networks.csv](../benchmarks/krylov/first_design_networks.csv)):

| Question | Answer |
| --- | --- |
| How much work is there to save? | 92 products with A, the count of GMRES ([Saad and Schultz, 1986](https://doi.org/10.1137/0907058)) |
| What is one product worth? | 2.1 µs, at one operation per nanosecond |
| What does HHL save at best? | One product per 32,000 runs |
| How fast must a run be to pay off? | 66 ps. IEEE 300, the best network, allows 0.12 ns |
| How long does a run take? | 350 µs at [IBM's estimate](feedback.md#counting-time-a-cost-per-step), 3 million times longer than 0.12 ns |
| What if no run ever failed? | 7.7 ns per run. The 16 x 16 grid, the best network, allows 56 ns |
| Is GMRES the solver to beat? | No. Sparse LU does the whole solve in 2.9 µs, the work of 1.4 products |

On the eight bus test cases a whole sparse LU solve costs as much as 1.0 to 1.6
products. The hybrid spends at least one product per HHL call, so even free HHL
runs would leave next to nothing to gain there. On all 13 networks the LU solve
takes at most 46 µs, less than a single HHL run.

![Break-even times on 13 networks, copies needed as a grid grows, and the classical work](../benchmarks/krylov/hhl_krylov.png)

One thing does improve with size: the copies of the solution state that halve
GMRES's work do not grow with the network (panel b and
[larger grids](#larger-grids)).

## How the two solvers share the work

HHL divides by the eigenvalues of A, so its output is mostly the slow part of the
solution, the modes with small eigenvalues, which a Krylov solver finds last. The
error of reading the state out is spread evenly over all modes, and A magnifies
its fast part. Each cycle uses both facts:

1. HHL solves for the current residual r, and the solution state |x⟩ is read out
   from N copies.
2. The result is added in full, even if the residual grows.
3. k products of MINRES
   ([Paige and Saunders, 1975](https://doi.org/10.1137/0712047)) remove the fast
   part of the read-out error.

The cycles end at ‖b − Ax‖ ≤ 1e-8 ‖b‖. In multigrid terms
([Briggs, Henson and McCormick, 2000](https://doi.org/10.1137/1.9780898719505))
HHL makes the coarse-grid correction and MINRES is the smoother. In control terms
it is a complementary filter
([Higgins, 1975](https://doi.org/10.1109/TAES.1975.308081)): one source for the
slow signals and another for the fast ones.

Every copy of |x⟩ interferes with the uniform state |u⟩. Outcome (0, i) has
probability (x_i + u_i)² / 4 and outcome (1, i) has (x_i − u_i)² / 4, so
(n0_i − n1_i) / (N u_i) estimates x_i without bias from any number of copies, with
a squared error of (n − 1) / N in total for n unknowns (our derivation, checked in
[test_hhl_krylov.py](../tests/test_hhl_krylov.py)).

HHL gets every advantage: an exact inverse, the largest rotation constant, a known
step length, and no charge for circuits and jobs. A solver that never fails is
counted as well. It stands for quantum linear solvers better than HHL.

The settings and what would count as a yes were
[committed before the run](https://github.com/TengWANG25/qtransient/commit/f0e1d17).
An [earlier design](https://github.com/TengWANG25/qtransient/commit/3a21309), also
fixed in advance, used HHL as the inner solver of a flexible GMRES
([van der Vorst and Vuik, 1994](https://doi.org/10.1002/nla.1680010404)). It keeps
the residual as small as possible and so hardly uses a noisy HHL direction. The
results below give HHL the better of the two designs on each network.

## Thirteen networks

The systems of the
[shot-budget guide](feedback.md#networks-the-controllers-had-not-seen), at one
operation per nanosecond. A product is counted with the vector updates of a
conjugate gradient step, 2 nnz(A) + 10 n operations. The price is that of the best
setting in the sweep, which favours HHL.

| System | Unknowns | κ | GMRES products | GMRES | Sparse LU, whole solve | HHL runs per product saved | Break-even time per HHL run | The same if no run fails |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Series RLC circuit | 2 | 19.9 | 2 | 56 ns | 15 ns | nothing saved | | |
| 2-section line | 4 | 6.8 | 4 | 240 ns | 37 ns | 9.5e6 | 6.3 fs | 6.3 fs |
| 9-bus | 8 | 59.1 | 8 | 1.0 µs | 125 ns | 1.4e6 | 93 fs | 7.9 ps |
| IEEE 14 | 13 | 119 | 13 | 3.0 µs | 246 ns | 4.9e5 | 0.46 ps | 71 ps |
| 8-section line | 16 | 6.8 | 8 | 2.0 µs | 169 ns | 2.0e5 | 1.3 ps | 8.4 ps |
| 24-bus RTS | 23 | 184 | 23 | 9.2 µs | 560 ns | 1.2e5 | 3.3 ps | 0.58 ns |
| IEEE 30 | 29 | 493 | 29 | 15 µs | 584 ns | 1.3e5 | 3.9 ps | 1.0 ns |
| 39-bus | 38 | 1580 | 38 | 24 µs | 750 ns | 5.0e5 | 1.3 ps | 1.9 ns |
| IEEE 57 | 56 | 799 | 56 | 54 µs | 1.5 µs | 2.5e4 | 39 ps | 4.0 ns |
| Grid 8 x 8 | 63 | 595 | 42 | 50 µs | 4.6 µs | 1.4e5 | 8.3 ps | 5.8 ns |
| IEEE 118 | 117 | 2896 | 92 | 193 µs | 2.9 µs | 3.2e4 | 66 ps | 7.7 ns |
| Grid 16 x 16 | 255 | 3318 | 87 | 433 µs | 46 µs | 3.4e5 | 15 ps | 56 ns |
| IEEE 300 | 299 | 1.1e5 | 252 | 1.3 ms | 8.5 µs | 4.4e4 | 0.12 ns | 31 ns |

- Diagonal scaling of A did not change the answer: 55 ps at best, on IEEE 57 (first
  design).
- With the package's `HHLSolver`, whose clock register is finite, the settings that
  halve the products need 6 to 50 % more of them on ten networks. On the 2-section
  line and the 9-bus case they no longer save any
  ([krylov_check.csv](../benchmarks/krylov/krylov_check.csv)).

## Larger grids

Square grids with random injections and the solver that never fails. Averages over
five draws of the injections, with the range in brackets, from
[krylov_grids.csv](../benchmarks/krylov/krylov_grids.csv):

| Unknowns | κ | GMRES products | Copies to cut them to 3/4 | Copies to halve them | Break-even time per copy | Per query to A | GMRES | Sparse LU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 63 | 595 | 44 | 4100 | 10,500 (10,100 to 10,800) | 2.7 ns | 4.5 ps | 53 µs | 4.6 µs |
| 255 | 3318 | 96 | 4080 | 10,700 (9100 to 13,200) | 25 ns | 7.4 ps | 478 µs | 46 µs |
| 1023 | 1.7e4 | 195 | 4590 | 10,600 (10,200 to 11,000) | 0.19 µs | 11 ps | 3.9 ms | 0.49 ms |
| 4095 | 8.2e4 | 389 | 4680 | 10,600 (10,200 to 11,000) | 1.6 µs | 20 ps | 32 ms | 5.0 ms |
| 16,383 | 3.9e5 | 763 | 4920 | 11,000 (10,800 to 11,200) | 12 µs | 31 ps | 249 ms | 47 ms |

**The copies stay the same from 63 to 16,383 unknowns**, as we expected before the
run. The best setting was 9 to 13 calls of 1000 copies on every grid, with 1, 2 to 4,
8, 16 and 32 products per cycle
([krylov_targets.csv](../benchmarks/krylov/krylov_targets.csv)). The reason is our
estimate, not a proof: a call leaves an error of relative size √(n / N), and k
products bring the residual down by another factor k, so a cycle gains √(n / N) / k.
GMRES's products grow as √n, so k can grow as √n too, and N stays. At 16,383
unknowns a single call reads the state with an error four times the size of the
state itself, and the products still turn it into progress.

**So a quantum solver gains on GMRES as networks grow.** A solver that prepares |x⟩
needs of the order of κ queries to A
([Costa et al., 2022](https://doi.org/10.1103/PRXQuantum.3.040303)). Counted as κ
queries per copy, the break-even time per query rises 1.5 to 1.8 times from each
grid to the next. By the rule fixed in advance that is a yes.

**It is still far from enough:**

- At 16,383 unknowns a query would have to finish in 31 ps. One error-correction
  cycle takes 1 µs in the conservative case of
  [Miyashita and Shimada (2026)](https://arxiv.org/abs/2602.09696), 32,000 times
  longer.
- Sparse LU needs 5.3 times less work than GMRES there. The products that the hybrid
  still makes at half of GMRES's count cost 2.4 times a whole LU solve before any
  quantum run is counted (panel c).

The constant count does not depend on random injections or on an exactly known step
length. With the settings above on the four smaller grids, 8500 to 12,300 copies
bring the products to 43 to 64 % of GMRES's for random injections, one load, five
generators and five loads, and a smooth profile. A step length that is wrong by 10 %
costs 2 to 10 % more copies
([krylov_robustness.csv](../benchmarks/krylov/krylov_robustness.csv)).

## Related work

- [Pareek et al. (2024)](https://arxiv.org/abs/2402.08617) compare HHL with
  conjugate gradients for DC power flow and find no practical advantage once the
  whole solution is read out.
- [Miyashita and Shimada (2026)](https://arxiv.org/abs/2602.09696) let HHL invert
  the small eigenvalues only and start a conjugate gradient solver from the result.
  They treat reading the state out as negligible. With 1 µs cycles they find no gain
  over conjugate gradients. The counts above put a number on that read-out for a
  hybrid with repeated calls.
- [Baglio (2026)](https://arxiv.org/abs/2612.18831) derives a break-even price for
  quantum linear solvers from shots, queries and gates, and concludes against an
  advantage for power flow on grids up to 9241 buses. We have read its abstract only.
- [PyQLAS](https://arxiv.org/abs/2610.41317) puts a variational quantum solver
  inside GMRES and tests it on the IEEE 118 Newton-Raphson Jacobian.

We found no study that reports a copy count independent of the network size, after
a short search.

## Limitations

- Times are operation counts at one operation per nanosecond, not measurements. One
  core of the machine used here did about two per nanosecond in SciPy's sparse
  products.
- Read-out sampling and failed HHL runs are the only errors. State preparation is
  free, and every call gets the same number of runs.
- The larger grids are synthetic. Real networks above 299 unknowns were not tested,
  nor were preconditioners other than diagonal scaling.
- Each solve stands alone. An EMT simulation reuses its LU factors at every step,
  which makes the classical solver cheaper still.

## Reproduce the study

```bash
python examples/hhl_krylov.py --out benchmark-run/krylov   # about 20 minutes on two cores
```

Without `--out`, the script writes to [benchmarks/krylov](../benchmarks/krylov),
where the archived results are. Every run is seeded. The archive was made with
Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Qiskit 2.6.3 and PYPOWER 5.1.21. The first
design's prices are reproduced by the script of
[commit 3a21309](https://github.com/TengWANG25/qtransient/commit/3a21309).
