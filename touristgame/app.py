"""Module for the Evolutionary Game Web Application."""

import traceback

import numpy as np
import streamlit as st

from touristgame.experiment import Experiment
from touristgame.montecarlo import SCENARIOS

SESSION_RESULT_KEYS = (
    "history_figures",
    "network_snapshots",
)


class EvolutionaryTouristGameWebPage:

    def __init__(self) -> None:
        self.reputation_threshold: int
        self.scenario: str
        self.random_seed: int
        self.network_size: int
        self.max_steps: int
        self.ext_agents_per_tgt_agent: int
        self.n_tgt_agents: int
        self.experiments: list[Experiment] = []

    def run_experiment(self) -> None:
        """Create and run the Monte Carlo simulation for the given parameters in multiple processes."""
        np.random.seed(self.random_seed)  # for reproducibility
        Z = [2, 6, 10, 14, 18]
        for i, z in enumerate(Z):
            p = Experiment(i, self.scenario, z, self.max_steps, self.network_size)
            self.experiments.append(p)
            p.start()
        for p in self.experiments:
            p.join()
        for p in self.experiments:
            p.terminate()

    def render_inputs(self) -> None:
        """Create input fields for simulation parameters."""
        column1, column2, column3, column4 = st.columns(4, vertical_alignment="bottom")
        column5, column6, column7, column8 = st.columns(4, vertical_alignment="bottom")

        self.scenario = column1.selectbox(
            "Select scenario", options=list(SCENARIOS.keys()), key="scenario_selection"
        )
        self.random_seed = column2.number_input(
            "Random seed",
            min_value=0,
            # max_value=1000,
            value=42,
            step=1,
            width=300,
        )
        self.network_size = column3.number_input(
            "Network size",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
            width=300,
        )
        self.max_steps = column4.number_input(
            "Max steps",
            min_value=10,
            max_value=10000,
            value=1000,
            step=10,
            width=300,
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
        if st.button("Run Simulation"):
            try:
                self.run_experiment()
            except Exception as e:
                traceback.print_exc()
                st.error(f"Monte-Carlo simulation is failed: {type(e).__name__}")
            st.success("Monte-Carlo simulation is finished with success.")

    def render_results(self) -> None:
        """Show the results of the Monte-Carlo simulation in a user-friendly format."""
        if not self.experiments:
            st.info("Please run the simulation to see the results.")
            return
        st.divider()
        st.header("Agent Payoff History and Strategy Evolution")
        result_box1, result_box2, result_box3, result_box4 = st.columns(4)

        with result_box1.container(border=True):
            st.subheader("Z=2")
            st.pyplot(self.experiments[0].history_fig)
        with result_box2.container(border=True):
            st.subheader("Z=6")
            st.pyplot(self.experiments[1].history_fig)
        with result_box3.container(border=True):
            st.subheader("Z=14")
            st.pyplot(self.experiments[3].history_fig)
        with result_box4.container(border=True):
            st.subheader("Z=18")
            st.pyplot(self.experiments[4].history_fig)

        st.divider()
        st.header("Network Snapshots at Different Time Steps")
        result_box5, result_box6, result_box7, result_box8 = st.columns(4)

        with result_box5.container(border=True):
            st.subheader("Z=2, t=10")
            st.pyplot(self.experiments[0].snapshot_figs[0])
        with result_box6.container(border=True):
            st.subheader("Z=2, t=30")
            st.pyplot(self.experiments[0].snapshot_figs[1])
        with result_box7.container(border=True):
            st.subheader("Z=2, t=100")
            st.pyplot(self.experiments[0].snapshot_figs[2])
        with result_box8.container(border=True):
            st.subheader("Z=2, t=10000")
            st.pyplot(self.experiments[0].snapshot_figs[3])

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
