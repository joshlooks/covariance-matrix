# covariance-matrix
Code and data associated with the paper: The covariance matrix of metapopulation disease models and applications to early warning signals

Primary author: Joshua Looker.
Other authors (contributed equally): Kat Rock, Louise Dyson
Corresponding author email address: joshua.looker@warwick.ac.uk

## Running the data-driven analysis
The `covid_pre_processing_*.ipynb` notebooks contain pre-processing code to process the census and UKHSA-case data for usage in the data-driven EWS analysis.

The `covid_eigs.ipynb` and `sir_results_*.ipynb` notebooks contains most of the final results used in the paper (with some supplementary results also included in the `supp_figures.ipynb` and `sir_null_model.ipynb` notebooks). All figures can be found in the `Rev_Figures` and `Rev_Figures_Small` directories.

## Simulation/Theoretical analysis
Code to run the simulations can be found in `meta_sim_*.py`, `sim_cluster_small.py` and `sim.sbatch` (note that these were run on a high-performance computing cluster).
To reproduce the main results from the paper, run the `meta_sim_cluster.py` file in a shell script (or slurm file for parallelisation) with arguments:
1) num: ID number for the outputs (for parallelisation)
2) identity: The type of simulation to run (either `constant`, `indec`, `betdec`, `seed`, or `newvar`).
Outputs are `npz` compressed numpy arrays/dictionaries that can then be read in (updating the file paths in the `sir_results_*` notebooks to match the file structure).

## Data sources
The raw case data used in `covid_pre_processing_*.ipynb` are not included (due to size constraints) in this repository, but can be found at: [case data download](https://ukhsa-dashboard.data.gov.uk/covid-19-archive-data-download).
We have included the ONS census data used as `ONS-population_2021-08-05.csv` and the mapping from LTLAs to NHS regions and UTLAs as `England_LTLA_NHSER.csv` and `ltls_to_nhs.csv`