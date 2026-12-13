"""Module for the Evolutionary Game Web Application."""

import os
import traceback
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from touristgame.experiment import Experiment
from touristgame.montecarlo import SCENARIOS
from touristgame.plotting import plot_history, plot_network_snapshot

SESSION_RESULT_KEYS = (
    "history_dataframes",
    "history_figures",
    "network_snapshots",
    "network_snapshot_figures",
)


class EvolutionaryTouristGameWebPage:

    def __init__(self) -> None:
        self.show_results_for_z: int
        self.scenario: str
        self.random_seed: int
        self.network_size: int
        self.max_steps: int
        self.ext_agents_per_tgt_agent: int
        self.n_tgt_agents: int
        self.experiments: list[Experiment] = []
        self.z_values: list[int] = [2, 6, 10, 14, 18]
        self.snapshot_steps: tuple[int, ...] = (9, 29, 99, 9999)
        self.history_fig: Figure
        self.snapshot_figs: list[Figure] = []

    def plot_history(self) -> None:
        """Plot the history of the simulation."""
        history_df = st.session_state["history_dataframes"][self.show_results_for_z]
        self.history_fig = plot_history(history_df)

    def plot_network_snapshots(self) -> None:
        """Plot the taken snapshots of the network."""
        snapshots = st.session_state["network_snapshots"][self.show_results_for_z]
        for i in range(snapshots.shape[0]):
            self.snapshot_figs.append(plot_network_snapshot(snapshots[i]))

    def load_experiment_results(
        self, results_dir: str, reputation_thresholds: tuple[int, ...]
    ) -> None:
        """Load the results of the Monte Carlo simulation from the temporary directory."""
        for rep in reputation_thresholds:
            history_df = pd.read_csv(
                os.path.join(
                    results_dir, f"simulation_history_{self.scenario}_Z{rep}.csv"
                ),
                index_col=0,
            )
            snapshot_matrix = np.load(
                os.path.join(
                    results_dir, f"simulation_snapshots_{self.scenario}_Z{rep}.npy"
                )
            )
            st.session_state["history_dataframes"][rep] = history_df
            st.session_state["network_snapshots"][rep] = snapshot_matrix

    def run_experiment(self) -> None:
        """Create and run the Monte Carlo simulation for the given parameters in multiple processes."""
        np.random.seed(self.random_seed)  # for reproducibility
        with TemporaryDirectory() as results_dir:
            for i, z in enumerate(self.z_values):
                p = Experiment(
                    i,
                    self.scenario,
                    z,
                    self.max_steps,
                    self.network_size,
                    self.snapshot_steps,
                    results_dir,
                )
                self.experiments.append(p)
                p.start()
            for p in self.experiments:
                p.join()
            self.load_experiment_results(results_dir, tuple(self.z_values))
            for p in self.experiments:
                p.terminate()

    def render_inputs(self) -> None:
        """Create input fields for simulation parameters."""
        column1, column2, column3, column4 = st.columns(4, vertical_alignment="bottom")
        column5, column6, _, _ = st.columns(4, vertical_alignment="bottom")

        self.scenario = column1.selectbox(
            "Select scenario", options=list(SCENARIOS.keys()), key="scenario_selection"
        )
        self.random_seed = column2.number_input(
            "Random seed", min_value=0, value=42, width=300
        )
        self.network_size = column3.number_input(
            "Network size", min_value=10, max_value=100, value=100, width=300
        )
        self.max_steps = column4.number_input(
            "Max steps", min_value=100, max_value=10000, value=1000, step=10, width=300
        )
        self.show_results_for_z = column5.selectbox(
            "Show Results for Reputation Threshold Z",
            options=self.z_values,
            key="show_results_for_z_selection",
        )
        self.ext_agents_per_tgt_agent = column5.number_input(
            "External agents per target agent",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
            width=300,
        )
        self.n_tgt_agents = column6.number_input(
            "Number of target agents",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            width=300,
        )
        # self.first_organism = column2.text_input("", width=300)

    def render_buttons(self) -> None:
        """Create buttons for each task and handle their click events."""
        button1, button2, button3, _ = st.columns(4)
        if button1.button("Run Simulation"):
            try:
                self.run_experiment()
            except Exception as e:
                traceback.print_exc()
                st.error(f"Monte-Carlo simulation is failed: {type(e).__name__}")
            st.success("Monte-Carlo simulation is finished with success.")
        if button2.button("Show Results"):
            self.plot_history()
            self.plot_network_snapshots()
            self.render_results()
        if button3.button("Clear All"):
            self.clear_all()
            st.success("All results are cleared.")

    def render_results(self) -> None:
        """Show the results of the Monte-Carlo simulation in a user-friendly format."""
        if not self.experiments:
            st.info("Please run the simulation to see the results.")
            return
        st.divider()
        st.header("Agent Payoff History and Strategy Evolution")
        result_box1, _ = st.columns(2)

        with result_box1.container(border=True):
            st.subheader(f"Z={self.show_results_for_z}, Scenario: {self.scenario}")
            st.pyplot(self.history_fig)

        st.divider()
        st.header("Network Snapshots at Different Time Steps")
        result_box5, result_box6, result_box7, result_box8 = st.columns(4)

        snap1, snap2, snap3, snap4 = self.snapshot_steps
        snap_fig1, snap_fig2, snap_fig3, snap_fig4 = self.snapshot_figs

        with result_box5.container(border=True):
            st.subheader(f"Z={self.show_results_for_z}, t={snap1 + 1}")
            st.pyplot(snap_fig1)
        with result_box6.container(border=True):
            st.subheader(f"Z={self.show_results_for_z}, t={snap2 + 1}")
            st.pyplot(snap_fig2)
        with result_box7.container(border=True):
            st.subheader(f"Z={self.show_results_for_z}, t={snap3 + 1}")
            st.pyplot(snap_fig3)
        with result_box8.container(border=True):
            st.subheader(f"Z={self.show_results_for_z}, t={snap4 + 1}")
            st.pyplot(snap_fig4)

    def clear_all(self) -> None:
        """Remove everything built so far, so the next simulation starts from the empty template."""
        for session_key in SESSION_RESULT_KEYS:
            st.session_state.pop(session_key, None)

    def run(self) -> None:
        """Start the Streamlit application."""
        st.set_page_config(layout="wide")
        st.title("Monte Carlo Simulation of the Evolutionary Tourist Game")
        self.render_inputs()
        self.render_buttons()
        self.render_results()


if __name__ == "__main__":
    EvolutionaryTouristGameWebPage().run()
