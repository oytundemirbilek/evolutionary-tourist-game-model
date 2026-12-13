"""Main entrypoint for the Tourist Game simulation."""

import multiprocessing

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from touristgame.montecarlo import MonteCarloSimulation
from touristgame.plotting import plot_history, plot_network_snapshot

# the reputation threshold Z is set to 2, 6, and 12


class Experiment(multiprocessing.Process):
    """Run the game on a square lattice in parallel for different parameters."""

    def __init__(
        self,
        p_id: int,
        scenario: str,
        reputation_threshold: int,
        max_steps: int = 10000,
        network_size: int = 100,
    ) -> None:
        super().__init__()
        self.p_id = p_id
        self.scenario = scenario
        self.reputation_threshold = reputation_threshold
        self.max_steps = max_steps
        self.network_size = network_size
        self.history_df: pd.DataFrame
        self.snapshot_matrix: np.ndarray
        self.history_fig: Figure
        self.snapshot_figs: list[Figure] = []

    def plot_history(self) -> None:
        """Plot the history of the simulation."""
        self.history_fig = plot_history(self.history_df)

    def plot_network_snapshots(self) -> None:
        """Plot the taken snapshots of the network."""
        for i in range(self.snapshot_matrix.shape[0]):
            self.snapshot_figs.append(plot_network_snapshot(self.snapshot_matrix[i]))

    def run(self) -> None:
        """Run the Monte Carlo simulation for the given parameters."""
        simulator = MonteCarloSimulation(
            size=self.network_size,
            scenario=self.scenario,
            reputation_threshold=self.reputation_threshold,
            max_steps=self.max_steps,
            snapshot_steps=(9, 29, 99, 9999),
        )
        # evolution process of different strategies over time steps t = 10, 30, 100, and 10,000

        # pass the process ID to set the position of the progress bar
        simulator.run(self.p_id)
        self.history_df = simulator.history_to_dataframe()
        self.snapshot_matrix = simulator.snapshots_to_matrix()
        self.plot_history()
        self.plot_network_snapshots()
        # np.save(
        #     f"results/simulation_snapshots_{self.scenario}_Z{self.reputation_threshold}.npy",
        #     snapshot_matrix,
        # )
        # history_df.to_csv(
        #     f"results/simulation_history_{self.scenario}_Z{self.reputation_threshold}.csv",
        #     index=True,
        # )
        # history_df = pd.read_csv(
        #     "simulation_history_scenario1.csv", index_col=0
        # )  # index is the step


if __name__ == "__main__":
    np.random.seed(42)  # for reproducibility
    Z = [2, 4, 6, 8, 10]
    processes = []
    for i, z in enumerate(Z):
        p = Experiment(i, "scenario1", z)
        processes.append(p)
        p.start()
    for p in processes:
        p.join()
    for p in processes:
        p.terminate()

    Z = [12, 14, 16, 18, 20]
    processes = []
    for i, z in enumerate(Z):
        p = Experiment(i, "scenario1", z)
        processes.append(p)
        p.start()
    for p in processes:
        p.join()
    for p in processes:
        p.terminate()
