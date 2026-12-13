"""Module for the Evolutionary Game Web Application."""

import os
import traceback
import zipfile
from io import BytesIO
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import streamlit as st

from touristgame.experiment import Experiment
from touristgame.montecarlo import SCENARIOS
from touristgame.plotting import plot_history, plot_network_snapshot

SESSION_RESULT_KEYS = (
    "history_dataframes",
    "history_figures",
    "network_snapshots",
    "network_snapshot_figures",
    "results_zip_name",
    "results_zip",
)


class EvolutionaryTouristGameWebPage:

    def __init__(self) -> None:
        self.show_results_for_z: int
        self.scenario: str
        self.random_seed: int
        self.network_size: int
        self.max_steps: int
        self.ext_agents_per_tgt_agent: int
        self.n_target_agents: int
        self.target_agent_selection_period: int
        self.z_values: list[int] = [2, 4, 6, 8, 10]
        self.snapshot_steps: tuple[int, ...] = (9, 29, 99, 9999)

    def check_assign_snapshots_steps(self) -> None:
        """Check if the snapshot steps are valid."""
        if any(step >= self.max_steps for step in self.snapshot_steps):
            self.snapshot_steps = tuple(
                self.max_steps * part // 4 - 1 for part in range(1, 5)
            )

    def plot_history(self) -> None:
        """Plot the history of the simulation."""
        history_df = st.session_state["history_dataframes"][self.show_results_for_z]
        st.session_state["history_figures"] = plot_history(history_df)

    def plot_network_snapshots(self) -> None:
        """Plot the taken snapshots of the network."""
        snapshots = st.session_state["network_snapshots"][self.show_results_for_z]
        st.session_state["network_snapshot_figures"] = {}
        for i in range(snapshots.shape[0]):
            snapshot_fig = plot_network_snapshot(snapshots[i])
            st.session_state["network_snapshot_figures"][i] = snapshot_fig

    def load_experiment_results(
        self, results_dir: str, reputation_thresholds: tuple[int, ...]
    ) -> None:
        """Load the results of the Monte Carlo simulation from the temporary directory."""
        st.session_state["history_dataframes"] = {}
        st.session_state["network_snapshots"] = {}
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
        experiments = []
        with TemporaryDirectory() as results_dir:
            for i, z in enumerate(self.z_values):
                p = Experiment(
                    i,
                    self.scenario,
                    z,
                    self.max_steps,
                    self.network_size,
                    self.n_target_agents,
                    self.ext_agents_per_tgt_agent,
                    self.target_agent_selection_period,
                    self.snapshot_steps,
                    results_dir,
                )
                experiments.append(p)
                p.start()
            for p in experiments:
                p.join()
            self.load_experiment_results(results_dir, tuple(self.z_values))
            for p in experiments:
                p.terminate()

    def render_inputs(self) -> None:
        """Create input fields for simulation parameters."""
        column1, column2, column3, column4 = st.columns(4, vertical_alignment="bottom")
        column5, column6, column7, _ = st.columns(4, vertical_alignment="bottom")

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
        self.check_assign_snapshots_steps()
        self.show_results_for_z = column5.selectbox(
            "Show Results for Reputation Threshold Z",
            options=self.z_values,
            key="show_results_for_z_selection",
        )
        self.ext_agents_per_tgt_agent = column5.number_input(
            "External agents per target agent",
            min_value=0,
            max_value=100,
            value=5,
            step=1,
            width=300,
        )
        self.n_target_agents = column6.number_input(
            "Number of target agents",
            min_value=0,
            max_value=self.network_size * self.network_size,
            value=100,
            step=1,
            width=300,
        )
        self.target_agent_selection_period = column7.number_input(
            "Target agent selection period",
            min_value=1,
            max_value=self.max_steps,
            value=1,
            step=1,
            width=300,
        )
        # self.first_organism = column2.text_input("", width=300)

    def build_results_zip(self, file_prefix: str) -> BytesIO:
        """Offer all shown plots as one ZIP file of PNG images."""
        named_figures = {
            f"history_{file_prefix}.png": st.session_state["history_figures"]
        }
        for step, snapshot_fig in zip(
            self.snapshot_steps, st.session_state["network_snapshot_figures"].values()
        ):
            named_figures[f"snapshot_{file_prefix}_t{step + 1}.png"] = snapshot_fig

        zip_buffer = BytesIO()
        with zipfile.ZipFile(zip_buffer, "w") as zip_file:
            for file_name, figure in named_figures.items():
                image_buffer = BytesIO()
                figure.savefig(image_buffer, format="png", dpi=300, bbox_inches="tight")
                zip_file.writestr(file_name, image_buffer.getvalue())
        return zip_buffer

    def render_buttons(self) -> None:
        """Create buttons for each task and handle their click events."""
        button1, button2, button3, button4 = st.columns(4)
        if button1.button("Run Simulation"):
            try:
                self.run_experiment()
                st.success("Monte-Carlo simulation is finished with success.")
            except Exception as e:
                traceback.print_exc()
                st.error(f"Monte-Carlo simulation is failed: {type(e).__name__}")
        if button2.button("Show Results"):
            try:
                self.plot_history()
                self.plot_network_snapshots()
                st.success("Results are successfully plotted.")
                file_prefix = f"{self.scenario}_Z{self.show_results_for_z}"
                st.session_state["results_zip"] = self.build_results_zip(file_prefix)
                st.session_state["results_zip_name"] = f"results_{file_prefix}.zip"
                st.success("Results are successfully built as zip.")
            except Exception as e:
                traceback.print_exc()
                st.error(f"Plotting results is failed: {type(e).__name__}")
        if button3.button("Clear All"):
            try:
                self.clear_all()
                st.success("All results are cleared.")
            except Exception as e:
                traceback.print_exc()
                st.error(f"Clear all failed: {type(e).__name__}")

        button4.download_button(
            label="Download plots",
            data=st.session_state.get("results_zip", b""),
            file_name=st.session_state.get("results_zip_name", "results.zip"),
            mime="application/zip",
            on_click="ignore",
            disabled="results_zip" not in st.session_state,
        )

    def render_results(self) -> None:
        """Show the results of the Monte-Carlo simulation in a user-friendly format."""
        if "history_figures" not in st.session_state:
            st.info("Click 'Show Results' to plot the results.")
            return
        st.divider()
        st.header("Agent Payoff History and Strategy Evolution")
        result_box1, _ = st.columns(2)

        with result_box1.container(border=True):
            st.subheader(f"Z={self.show_results_for_z}, Scenario: {self.scenario}")
            st.pyplot(st.session_state["history_figures"])

        st.divider()
        st.header("Network Snapshots at Different Time Steps")
        result_box5, result_box6, result_box7, result_box8 = st.columns(4)

        snap1, snap2, snap3, snap4 = self.snapshot_steps
        snap_fig1, snap_fig2, snap_fig3, snap_fig4 = st.session_state[
            "network_snapshot_figures"
        ].values()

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
