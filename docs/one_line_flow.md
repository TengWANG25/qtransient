# Reading out one line flow

A quantum solver loses against sparse LU when the
[whole solution is read out](hhl_krylov.md). This study asks whether it wins when only one
number is wanted. We counted what the flow on one line of a DC power flow takes on the 44
networks of that study, 1354 to 78,484 buses from
[PGLib-OPF v23.07](https://github.com/power-grid-lib/pglib-opf)
([Babaeinejadsarookolaee et al., 2019](https://arxiv.org/abs/1908.02788)). Their original
sources are listed [below](#networks). The rules were
[committed before the run](https://github.com/TengWANG25/qtransient/commit/f955a52).

**It does not. With error-correction cycles of 1 µs the known method takes at least 378 times as
long as sparse LU on every network, and at least 13,000 times as long on the 21 models of
real grids.** In small steps, with ranges over the networks from
[networks.csv](../benchmarks/one_line_flow/networks.csv),
[verdicts.csv](../benchmarks/one_line_flow/verdicts.csv) and
[gap.csv](../benchmarks/one_line_flow/gap.csv):

| Question | Answer |
| --- | --- |
| What is wanted? | The flow on one line with an error of 1 %. We take the line that is easiest for the quantum computer |
| Why is one number cheaper than the whole solution? | With T uses of the solution state, the error of [amplitude estimation](https://doi.org/10.1090/conm/305/05215) falls as 1/T, that of sampling as 1/√T |
| How many uses does it take at least? | 124 to 474, because the flow is an amplitude of only 0.10 to 0.34 in the state |
| How many queries to the network data does the known method take? | 1.4 to 41 million. It needs 1714 to 5955 uses, and each one is a new quantum solve with 445 to 7657 queries |
| How long does sparse LU take? | 38 µs to 27 ms, and it gives all flows |
| So how fast must a query be? | 9 ps to 2.6 ns |
| How fast can a query be? | It takes at least one cycle of quantum error correction. [Google Quantum AI (2024)](https://arxiv.org/abs/2408.13687) measured 1.1 µs, and we count 1 µs |
| How long does the quantum computer take then? | 1.4 to 41 s. That is [at least 378 times as long](#how-much-longer-than-sparse-lu) as sparse LU, and at least 13,000 times as long on the models of real grids |
| Does a larger error help? | No. Even an error of 100 % leaves at most 0.72 µs |
| Would better constants help? | No. The best scaling known, with every constant set to one, leaves 5 ns to 0.86 µs. The known solver with the fewest uses possible still takes at least 30 times as long as sparse LU |
| Is it ruled out for every algorithm? | No. If every use took a single query, 24 of the networks would leave 1 µs or more. The largest network leaves time for 80 queries of 1 µs per use |
| Can several quantum computers share the work? | They can share the uses ([Labib et al., 2024](https://arxiv.org/abs/2405.14697)). If the number of queries stays the same, it takes at least 378 of them to match one processor core. But one use alone takes longer than sparse LU on 29 networks, among them all 21 models of real grids |
| At what size would the known method win? | At about 10⁸ buses, if the trend of the synthetic networks goes on that far, or at 2.5 million at the best end of its interval. The models of real grids [show no trend](#networks) |
| What if the same line is wanted again, for new injections? | Then every count is too slow. The stored PTDF row gives the flow in 2n operations for n buses, and even a single query per use leaves at most 0.47 µs |
| What if cycles become 1000 times faster? | At 1 ns, the optimistic case of [Miyashita and Shimada (2026)](https://arxiv.org/abs/2602.09696), the known method would allow one cycle per query on 6 networks. The look-up in a query needs 11 to 17 cycles, and it allows those on none |

![Queries for one line flow on 44 networks, and the time that one query may take against sparse LU and against a stored PTDF row](../benchmarks/one_line_flow/one_line_flow.png)

Panels (b) and (c) show the time that one query may take if the quantum computer is to
match the classical one. The solid line is a cycle of 1 µs, the dashed one a look-up among
all lines of the network at that speed.

## What is counted

The flow on a line is an inner product, f = c · L⁻¹p, of the injections p and a vector c
that belongs to the line. A quantum computer reads it as the amplitude
a = f / (length × length) between two states. The solver can work on the injections (the
state holds the angles), on the line (its PTDF row) or half on each. The last one is the
state of the flows, whose amplitude on a line is proportional to f √x for the reactance x.

A use is one preparation of the state, and a query is one look at the network data in
superposition. For an error e of the amplitude:

| Count | Uses | Queries per use |
| --- | --- | --- |
| Known method | 2π √(1 − a²) / e by [canonical amplitude estimation](https://doi.org/10.1090/conm/305/05215), right in at least 81 % of the runs | √κ ln(2√2 / e) by the solver of [Dalzell (2024)](https://arxiv.org/abs/2406.12086) |
| Best scaling known | √(1 − a²) / (2e), the [Heisenberg limit](https://doi.org/10.1103/PhysRevLett.96.010401) of the standard deviation | √ET, the steps of a quantum walk ([Apers and Piddock, 2022](https://arxiv.org/abs/2211.16379)) without constants, logarithms and a factor 1/e |
| One query per use | The same, for the best of the three states | 1 |

- **κ** is the condition number of the network Laplacian, scaled by its diagonal: 3400 to
  970,000. The square root is enough because the flows solve a system with the weighted
  incidence matrix, a result of [Wang (2017)](https://arxiv.org/abs/1311.1851). The steps
  and a test are [below](#why-the-square-root-is-enough).
- **ET** is the escape time of the flow, Σ d θ² / Σ p θ for the weighted degree d of each
  bus and angles with Σ d θ = 0. Its root is 10 to 248.
- **In favour of the quantum computer**, the lengths, the state of the line and the
  loading of the injections cost nothing.
- **Lines** are all branches in a loop. A line in no loop carries the sum of the
  injections behind it. The median line takes 13 to 323 times the queries of the easiest
  one with the known method.
- **Negative reactances** occur in 15 networks. Buses with a negative diagonal entry are
  eliminated first, which is exact. Three networks keep 2 to 4 negative eigenvalues, which
  enter with their absolute values.

## How much longer than sparse LU

The time of the quantum computer over that of sparse LU, at one cycle of 1 µs per query, from
[gap.csv](../benchmarks/one_line_flow/gap.csv). LU is counted at one operation per nanosecond.
KLU, timed on one core of an Intel Core Ultra 7 265K with its ordering, took 1.1 to 10 times
as long ([lu_times.csv](../benchmarks/one_line_flow/lu_times.csv)).

| What | LU counted | KLU measured |
| --- | --- | --- |
| Known method, all 44 networks | At least 378 times | At least 308 times |
| Known method, 21 models of real grids | At least 13,000 times | At least 2300 times |
| The same solver with the fewest uses possible | At least 30 times | At least 24 times |
| Known method for a number with an amplitude of 0.71 | At least 59 times | At least 36 times |
| One use alone takes longer than LU | On 29 networks, 21 of them real | On 20 networks, 17 of them real |

## Why the square root is enough

[Wang (2017)](https://arxiv.org/abs/1311.1851) states in Section 3.2 that the system of the
flows has the square root of the condition number of the Laplacian system. We add the
scaling by the diagonal, the number of queries and the networks with negative reactances.
$A$ is the incidence matrix, $W$ holds the weights $1/x$ of the lines, $D$ is the diagonal
of the Laplacian $L=A^TWA$, and $\lambda$ is the smallest nonzero eigenvalue of the scaled
Laplacian $D^{-1/2}LD^{-1/2}$.

1. **The flows solve Kirchhoff's current law.** With $M=W^{1/2}AD^{-1/2}$ it reads
   $M^Tg=D^{-1/2}p$. The state of the flows $g=W^{1/2}A\theta$ lies in the range of $M$, so
   it is the minimum-norm solution.
2. **M has the condition number √κ.** $M^TM$ is the scaled Laplacian, so the singular values
   of $M$ are the square roots of its eigenvalues.
3. **One query applies M.** It takes a bus to the ends of its lines, with the amplitude
   $1/\sqrt{xd}$ for the diagonal entry $d$ of the bus. The difference between the two ends
   of each line needs no data and gives $M/\sqrt{2}$.
4. **The solver does the rest.** [Dalzell (2024)](https://arxiv.org/abs/2406.12086) reaches
   the minimum-norm solution to a trace distance $e$ with
   $2\lceil\sqrt{2/\lambda}\ln(2\sqrt{2}/e)/2\rceil$ uses of $M$, if the norm of the
   solution is known. That is at most $\sqrt{2\kappa}\ln(2\sqrt{2}/e)+2$.

For positive definite systems in general, the queries grow at least in proportion to κ
([Orsucci and Dunjko, 2021](https://arxiv.org/abs/2101.11868)). That bound does not apply
here, because the lines of the network already give a factor $M$ of the Laplacian.

[flow_state.py](../examples/flow_state.py) tests this on the networks for a trace distance of
0.001, with the results in [flow_state.csv](../benchmarks/one_line_flow/flow_state.csv):

| Question | Answer |
| --- | --- |
| On how many networks does it hold? | 41 of 44 |
| What if a reactance is negative? | Then the root of its weight is not real. On 12 of the 15 networks with such lines, they all touch buses with a negative diagonal entry, and a group of these buses with all its lines has no negative eigenvalue. The group then takes the place of its lines, every use of M takes a second query, and √2 in step 4 becomes at most 1.601 |
| Which networks are left? | case2853_sdet, case9241_pegase and case13659_pegase, which keep negative eigenvalues. There √κ is an assumption. With it they take more than 46,000 times as long as sparse LU, so the answer does not depend on them |
| Does the solver get as close as promised? | Yes, on all 41. The trace distance is 0.00062 to 0.00075 after 464 to 6620 uses of M |
| Are all these uses needed? | Nearly, 93 to 96 % of them |
| Is √κ in the known count high enough? | Almost. It is at most 0.4 % below step 4 on the 29 networks without negative reactances, and at most 12 % on the other 12, before their second query |
| What if only the proven steps count, with the line read out directly? | One line flow then takes at least 587 times as long as sparse LU, instead of 378 times |

## Networks

Thirteen of the 44, from [networks.csv](../benchmarks/one_line_flow/networks.csv). The
last three columns give the time per query that would match sparse LU. A cycle of 1 µs divided
by that time gives the factor by which the quantum computer takes longer.

| Case | Grid | Buses | Sparse LU | Uses | Queries, known method | Known method | Best scaling | One query per use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1354_pegase | Europe | 1354 | 38 µs | 288 | 2.1 million | 0.018 ns | 8.8 ns | 0.13 µs |
| 1888_rte | France | 1888 | 48 µs | 463 | 5.4 million | 0.0089 ns | 11 ns | 0.10 µs |
| 2383wp_k | Poland | 2383 | 110 µs | 179 | 3.4 million | 0.032 ns | 11 ns | 0.61 µs |
| 3012wp_k | Poland | 3012 | 150 µs | 136 | 2.0 million | 0.074 ns | 18 ns | 1.1 µs |
| 6468_rte | France | 6468 | 290 µs | 474 | 6.0 million | 0.048 ns | 40 ns | 0.62 µs |
| 9241_pegase | Europe | 9241 | 600 µs | 427 | 41 million | 0.015 ns | 15 ns | 1.4 µs |
| 13659_pegase | Europe | 13,659 | 650 µs | 381 | 36 million | 0.018 ns | 16 ns | 1.7 µs |
| 2000_goc | synthetic | 2000 | 120 µs | 250 | 2.6 million | 0.046 ns | 29 ns | 0.48 µs |
| 4020_goc | synthetic | 4020 | 1.5 ms | 124 | 1.5 million | 1.0 ns | 420 ns | 12 µs |
| 10192_epigrids | synthetic | 10,189 | 2.9 ms | 200 | 1.6 million | 1.8 ns | 730 ns | 15 µs |
| 19402_goc | synthetic | 19,402 | 10 ms | 243 | 3.9 million | 2.6 ns | 850 ns | 42 µs |
| 30000_goc | synthetic | 30,000 | 4.2 ms | 292 | 14 million | 0.31 ns | 80 ns | 14 µs |
| 78484_epigrids | synthetic | 78,478 | 27 ms | 331 | 13 million | 2.0 ns | 320 ns | 81 µs |

**Does size help?** A little, on the synthetic networks. For n buses, with 95 % intervals
from [fit.csv](../benchmarks/one_line_flow/fit.csv):

| Quantity | All networks | Real grids alone | Synthetic networks alone |
| --- | --- | --- | --- |
| Uses of the state of the flows | n^0.09 (−0.04 to 0.22) | n^0.26 (−0.13 to 0.65) | n^0.04 (−0.08 to 0.17) |
| Queries, known method | n^0.75 (0.50 to 1.00) | n^1.30 (0.74 to 1.85) | n^0.59 (0.33 to 0.85) |
| Work of sparse LU | n^1.39 (1.16 to 1.63) | n^1.31 (1.08 to 1.55) | n^1.42 (1.09 to 1.74) |
| Time per query to match LU, known method | n^0.64 (0.22 to 1.06) | n^0.02 (−0.67 to 0.71) | n^0.82 (0.30 to 1.35) |

On the synthetic networks this time would reach 1 µs at about 10⁸ buses, or at 2.5 million
with the steepest slope of the interval. The largest network here has 78,478 buses, so
this is a rough extrapolation. With every constant set to one, the trend reaches 1 µs at about
240,000 buses, which is enough for one cycle but not for a look-up.

**Where do the networks come from?** All 44 are files of PGLib-OPF v23.07. The library
[encourages its users](https://github.com/power-grid-lib/pglib-opf#citation-guidelines) to
cite the sources in the file headers as well. These files ask for a citation:

| Networks | Source |
| --- | --- |
| The 8 French networks (rte) | [Josz et al. (2016)](https://arxiv.org/abs/1603.01533) |
| 1354_pegase, 2869_pegase, 9241_pegase | [Fliscounakis et al. (2013)](https://doi.org/10.1109/TPWRS.2013.2251015) |
| 13659_pegase | [Josz et al. (2016)](https://arxiv.org/abs/1603.01533) and [Fliscounakis et al. (2013)](https://doi.org/10.1109/TPWRS.2013.2251015) |
| 8387_pegase | [Villella et al. (2012)](https://doi.org/10.1109/ISGTEurope.2012.6465783) and [Capitanescu and Wehenkel (2013)](https://doi.org/10.1016/j.epsr.2012.10.001) |
| 2000_goc, 10000_goc, 30000_goc | [Birchfield et al. (2017)](https://doi.org/10.1109/TPWRS.2016.2616385) |
| The 5 epigrids networks | [Snodgrass (2021)](https://asset.library.wisc.edu/1711.dl/C52H52OIGM6TF8U/R/file-f4176.pdf) |

The other 23 ask for none. Their headers credit Roman Korab (the 8 Polish networks), the
University of Wisconsin-Madison (9 synthetic ones) and the Pacific Northwest National
Laboratory (6 synthetic ones).

We have read Josz et al. in full. Their counts of negative reactances equal those in
[networks.csv](../benchmarks/one_line_flow/networks.csv) on all 12 networks that both have.
The other five are credited only as the sources of the data.

## Checks

- A separate program, written from the rules with its own file reader and dense algebra,
  gave the same counts on eight networks to 4 parts in a million.
- On the easiest line of all 44 networks, the exact outcome distribution of amplitude
  estimation puts the error below 1.01 % with a probability of 0.81 to 1.
- The first run had counted √ET 1.4 to 2.9 times too large. It was corrected and repeated,
  and no answer changed.
- With the [measured times of KLU](#how-much-longer-than-sparse-lu) the known method leaves at
  most 3.2 ns per query. The best scaling leaves 1.0 to 1.2 µs on three networks and less than
  1 µs on the others. One query per use leaves 1 µs on all 44 and a look-up on 11, and time for
  at most 129 queries per use.

## Related work

- [Pareek et al. (2024)](https://arxiv.org/abs/2402.08617) compare the complexity of HHL
  and conjugate gradients for DC power flow. On PGLib systems they find no speed-up even
  for a single read-out unless the condition number is reduced. We compute the amplitude of
  every line flow, take faster quantum methods and compare with sparse LU.
- [Wang (2017)](https://arxiv.org/abs/1311.1851) gives quantum algorithms for the currents
  and voltages of large networks, among them the current on one line. The square root in the
  known count comes from there. The counts have no constants. They are polynomial in 1/λ for
  the spectral gap λ of the normalized Laplacian, and he shows that this cannot be avoided in
  general.
- [Jaques and Rattew (2023)](https://arxiv.org/abs/2305.10310) argue that hardware which
  serves quantum look-ups could run a parallel classical algorithm instead. Then the
  counts can be compared directly. Sparse LU does the work of 1.5 to 29 products with the
  matrix, and the three read-outs need at least 124 queries.

## Limitations

- **One cycle per query is generous.** A query contains a look-up among all lines of the
  network. The fastest circuits known need log2(m) layers of gates for m lines
  ([Jaques and Rattew, 2023](https://arxiv.org/abs/2305.10310)), here 11 to 17 cycles. At
  1 µs per cycle the best scaling leaves that on no network, and one query per use on 7.
- **The answer depends on the cycle time.** With cycles of 1 ns the best scaling, with every
  constant set to one, would allow the look-up on 38 networks. A new network would then be
  an open question.
- **Other numbers.** A number with an amplitude of 0.71 in the state of the flows takes at
  least 50 uses for 1 %. The known method then leaves at most 17 ns per query. The best
  scaling leaves 1 µs or more on 10 networks, but on none the time of a look-up.
- **Other algorithms.** The third count holds for the three states above. For the state of
  the flows it also covers every preconditioner.
- **Other problems.** All of this is for the DC power flow, where sparse LU is cheap.

## Reproduce the study

```bash
git clone https://github.com/power-grid-lib/pglib-opf   # the files used here are commit dc6be4b
python examples/one_line_flow.py pglib-opf --out benchmark-run/one_line_flow   # 5 minutes on four cores
python examples/flow_state.py pglib-opf --out benchmark-run/one_line_flow   # half a minute on two cores
python -m pip install kvxopt
python examples/one_line_flow.py pglib-opf --out benchmark-run/one_line_flow --parts measure
```

Without `--out`, the scripts write to
[benchmarks/one_line_flow](../benchmarks/one_line_flow), where the archived results are. With
`--parts` and nothing behind it, `one_line_flow.py` makes the tables and the figure again from
the archived counts in a few seconds.
They were made with Python 3.10, NumPy 2.2.6, SciPy 1.15.3 and kvxopt 1.3.3.1. Python 3.13
with NumPy 2.5.3 and SciPy 1.18.1 gave identical files.
