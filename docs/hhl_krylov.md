# HHL inside a classical solver

This study lets a few HHL solves take over part of the work of a classical solver. HHL runs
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
GMRES's work do not grow with a square grid (panel b and
[larger grids](#larger-grids)). On [transmission networks](#transmission-networks)
that takes a better read-out.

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

**So a quantum solver gains on GMRES as the grids grow.** A solver that prepares |x⟩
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

## Transmission networks

To see whether the constant copy count holds on networks that are not square grids, we
repeated the test for the DC power flow on the 44 cases above 1000 buses of
[PGLib-OPF v23.07](https://github.com/power-grid-lib/pglib-opf)
([Babaeinejadsarookolaee et al., 2019](https://arxiv.org/abs/1908.02788)). By their
file headers 21 of them model the real grids of France, Poland and Europe, with up
to 13,659 buses. The other 23 are synthetic, with up to 78,484 buses. The rules were
[committed before the run](https://github.com/TengWANG25/qtransient/commit/3269e1e).

Some headers also ask to cite an original source. These sources are
[Josz et al. (2016)](https://arxiv.org/abs/1603.01533) for France and Europe,
[Fliscounakis et al. (2013)](https://doi.org/10.1109/TPWRS.2013.2251015),
[Villella et al. (2012)](https://doi.org/10.1109/ISGTEurope.2012.6465783) and
[Capitanescu and Wehenkel (2013)](https://doi.org/10.1016/j.epsr.2012.10.001) for Europe, and
[Birchfield et al. (2017)](https://doi.org/10.1109/TPWRS.2016.2616385) and
[Snodgrass (2021)](https://asset.library.wisc.edu/1711.dl/C52H52OIGM6TF8U/R/file-f4176.pdf)
for synthetic networks. A [table](one_line_flow.md#networks) shows which file asks for which.

**With the read-out used so far, the constant count does not hold. With a read-out
that learns from earlier cycles, it does.** In small steps, with 95 % intervals from
[pglib_fit.csv](../benchmarks/krylov/pglib_fit.csv) for n unknowns:

| Question | Answer |
| --- | --- |
| Is the count constant with the read-out of the grids? | No. It grows as n^0.62 (0.37 to 0.87) and reaches 773,000 copies at 78,484 buses |
| Why? | The read-out is noisiest on the buses where the solution is largest, and the slow modes of a network sit on few buses |
| How few? | About 170 of 24,464 buses in one case. On a square grid, nearly all |
| What helps? | A reference state shaped by the corrections of the earlier cycles |
| Is the count constant then? | Yes, by the rule set in advance: n^0.06 (−0.16 to 0.28) |
| On the real grids alone? | Undecided: n^0.15 (−0.62 to 0.92). The French networks need 49,000 to 157,000 copies, more on the larger ones |
| What is special about the French networks? | 75 to 80 branches with a negative reactance. The matrix has as many negative eigenvalues |
| What helps there? | Eliminating the buses with a negative diagonal entry first, which is exact. The real grids then give n^0.09 (−0.15 to 0.33) |
| How many copies does it take in the end? | 9900 to 32,000 on all 44 networks |
| Does this speed up a power flow? | No. A whole sparse LU solve costs 1.5 to 29 products. The classical half of the hybrid costs 12 to 390 times that |

The learned reference was part of the rules. The elimination was added after the run,
to test our explanation for the French networks. "Few buses" is the participation
number 1 / Σ d_i², where d_i is the share of the slow modes on bus i.

![Copies that halve GMRES's products on 44 networks with two read-outs, and the classical work](../benchmarks/krylov/pglib_copies.png)

Fifteen of the networks, from
[pglib_networks.csv](../benchmarks/krylov/pglib_networks.csv) and
[pglib_checks.csv](../benchmarks/krylov/pglib_checks.csv):

| Case | Grid | Unknowns | GMRES products | Sparse LU, in products | Copies, uniform reference | Copies, learned reference | The same after elimination |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1354_pegase | Europe | 1353 | 509 | 1.6 | 24,700 | 13,800 | |
| 1888_rte | France | 1887 | 1017 | 1.5 | 62,600 | 50,400 | 10,200 |
| 2383wp_k | Poland | 2382 | 1352 | 2.7 | 44,700 | 19,100 | |
| 2848_rte | France | 2847 | 1080 | 1.7 | 92,000 | 83,000 | 14,400 |
| 3012wp_k | Poland | 3011 | 1227 | 3.0 | 82,000 | 34,800 | 18,900 |
| 6468_rte | France | 6467 | 1262 | 2.7 | 202,000 | 156,000 | 32,200 |
| 8387_pegase | Europe | 8386 | 1800 | 3.6 | 32,900 | 13,900 | |
| 9241_pegase | Europe | 9240 | 1833 | 3.6 | 104,000 | 33,300 | 18,700 |
| 13659_pegase | Europe | 13,658 | 2141 | 2.7 | 98,000 | 24,400 | 13,700 |
| 2000_goc | synthetic | 1999 | 592 | 3.4 | 30,300 | 11,000 | |
| 5658_epigrids | synthetic | 5657 | 543 | 7.7 | 65,900 | 13,800 | |
| 10000_goc | synthetic | 9999 | 1453 | 6.3 | 23,700 | 11,100 | |
| 24464_goc | synthetic | 24,463 | 3766 | 11.7 | 267,000 | 14,400 | |
| 30000_goc | synthetic | 29,999 | 2741 | 8.4 | 31,200 | 10,700 | |
| 78484_epigrids | synthetic | 78,477 | 2280 | 19.4 | 773,000 | 19,000 | |

**How the learned reference works.** Every copy of |x⟩ interferes with a state of
known amplitudes a_i, and the estimate of x_i has a variance of about
(x_i² / a_i² + 1) / (2 N) (our derivation, checked in
[test_hhl_krylov_pglib.py](../tests/test_hhl_krylov_pglib.py)). With the uniform
state, a_i² = 1 / n, that is large where x_i is large. The learned state is half
uniform and half the mean shape of the corrections made so far, which the classical
part has anyway. It is known that eigenvectors of a network Laplacian can be confined
to a small part of the network
([Localization phenomena in large-scale networked systems](https://arxiv.org/abs/2412.00252)).

**What carries over from the grids.** The 29 networks without a negative reactance
need 9900 to 19,100 copies with the learned reference, over a 58-fold range of sizes.
The square grids need 6300 to 10,600 by the same rules. Random injections in place of
the networks' own loads give 10,800 to 14,900 copies on five networks.

**What it is worth.** On those 29 networks a query to A would have to finish in 9 to
140 ps to beat GMRES, counted as κ queries per copy as above. Whether that time rises
with size, as on the grids, is not clear: n^0.19 (−0.10 to 0.48). And GMRES is not the
solver to beat. At 78,484 buses sparse LU does the whole solve with 118 times less
work.

**What we got wrong.** Before the runs we estimated the copies from ten random vectors
per network. The estimates were too low, by a factor of 1.7 with the uniform and 1.5
with the learned reference on average. They were within a factor of two on 37 and 44
of the 49 systems, short of the 45 that we had set as the bar.

## Related work

- [Pareek et al. (2024)](https://arxiv.org/abs/2402.08617) compare HHL with
  conjugate gradients for DC power flow and find no practical advantage once the
  whole solution is read out.
- [Miyashita and Shimada (2026)](https://arxiv.org/abs/2602.09696) let HHL invert
  the small eigenvalues only and start a conjugate gradient solver from the result.
  They treat reading the state out as negligible. With 1 µs cycles they find no gain
  over conjugate gradients, and with 1 ns cycles one from about 2^36 unknowns. The counts
  above put a number on that read-out for a hybrid with repeated calls.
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
- Preconditioners other than diagonal scaling were not tested. They would cut
  GMRES's products and may change the copy count.
- The European cases of PGLib have the size and structure of the real grid, but
  fictitious data by their own headers. The largest network built from a real grid has
  13,659 buses.
- The learned reference has to be prepared once per copy. That is not counted.
- The whole solution is read out. What a single number takes is counted in
  [Reading out one line flow](one_line_flow.md).
- Each solve stands alone. An EMT simulation reuses its LU factors at every step,
  which makes the classical solver cheaper still.

## Reproduce the study

```bash
python examples/hhl_krylov.py --out benchmark-run/krylov   # about 20 minutes on two cores
git clone https://github.com/power-grid-lib/pglib-opf      # the files used here are commit dc6be4b
python examples/hhl_krylov_pglib.py pglib-opf --out benchmark-run/krylov   # about 70 minutes
```

Without `--out`, the scripts write to [benchmarks/krylov](../benchmarks/krylov),
where the archived results are. Every run is seeded. The archive was made with
Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Qiskit 2.6.3 and PYPOWER 5.1.21. The first
design's prices are reproduced by the script of
[commit 3a21309](https://github.com/TengWANG25/qtransient/commit/3a21309).
