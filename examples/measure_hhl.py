"""Sample one HHL solve for a two-node resistive network, entirely offline."""

import numpy as np

from qtransient.measurement import sample_hhl


def main():
    # One 1-ohm resistor from each node to ground and one between the nodes.
    # Inject 1 A at the first node. The voltage solution is [2/3, 1/3] V.
    G = np.array([[2.0, -1.0], [-1.0, 2.0]])
    current = np.array([1.0, 0.0])
    print("Classical voltages (V)", np.linalg.solve(G, current))
    print("Estimating the second node's share of squared voltage")
    for error in (0.0, 0.02):
        result = sample_hhl(G, current, component=1, clock_qubits=2,
                            shots=8192, seed=7, readout_error=error)
        print(f"\nExtra readout flips per bit {error:.1%}")
        print(f"Accepted {result.accepted}/{result.shots}, "
              f"ideal fraction {result.ideal_acceptance:.4f}")
        if not result.accepted:
            print("No conditional estimate. Increase the shot budget.")
            continue
        lo, hi = result.probability_ci95
        print(f"Observed fraction {result.probability:.4f}, "
              f"95% interval [{lo:.4f}, {hi:.4f}], "
              f"ideal fraction {result.ideal_probability:.4f}")


if __name__ == "__main__":
    main()
