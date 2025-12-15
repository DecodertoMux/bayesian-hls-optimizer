import pathlib
import pprint
from typing import Any
import numpy as np
import matplotlib.pyplot as plt
import csv
from tqdm import tqdm, trange

from hlsfactory.datasets_builtin import (
    dataset_machsuite_builder,  # Probably best
    dataset_polybench_builder,
    dataset_chstone_builder,
    dataset_accelerators_builder,
)

from hlsfactory.flow_vitis import (
    VitisHLSSynthFlow,
    auto_find_synth_report,
    DesignHLSSynthData,
)

from hls_utils import DesignSpace
from ax import Client, RangeParameterConfig, ChoiceParameterConfig
import tempfile

# Configuration
VITIS_HLS_PATH = pathlib.Path("/zfsspare/opt/Xilinx/Vitis_HLS/2023.1/")
VITIS_HLS_BIN = VITIS_HLS_PATH / "bin" / "vitis_hls"
VITIS_JOBS = 8  # Maximum number of parallel jobs for synthesis
VITIS_TIMEOUT = 60 * 15  # 15 minutes timeout for synthesis

# Global variables
design_space = None
syn_flow = None


def figure_of_merit(synth_data: DesignHLSSynthData) -> float:
    """
    Calculate a figure of merit for HLS synthesis results.
    Larger values indicate better designs.

    This function calculates:
    - Area = LUT/10k + FF/15k + DSP/100 + BRAM/50
    - Delay = latency / 1,000,000
    - Returns negative area*delay

    Args:
        synth_data: HLS synthesis data containing performance and resource metrics

    Returns:
        Float representing negative area*delay (larger/closer to zero is better)
    """
    # Calculate area using the specified formula
    area = (
        synth_data.resources_lut_used / 10_000
        + synth_data.resources_ff_used / 15_000
        + synth_data.resources_dsp_used / 100
        + synth_data.resources_bram_used / 50
    )

    # Calculate delay
    delay = synth_data.latency_average_cycles / 1_000_000

    # Area-delay product (negative because we want to minimize, but Ax maximizes)
    area_delay_product = area * delay

    return -area_delay_product


def create_ax_parameters(design_space_choices: dict[str, Any]) -> list:
    """
    Convert design space choices to Ax parameter configurations.

    Args:
        design_space_choices: Dictionary of parameter choices from design space

    Returns:
        List of Ax parameter configurations
    """
    parameters = []

    # Convert the "choices" dictionary from hls utils to Ax Parameters.
    # HINT: If all the values are .isdigit() then you should cast them to int.
    # If it is an ordered parameter, consider "is_ordered"
    # NOTE: https://ax.readthedocs.io/en/stable/api.html#ax.api.configs.ChoiceParameterConfig

    for key, value in design_space_choices.items():
        options = value["options"]
        is_ordered = value.get("ordered", False)
        # Determine if all options are integers

        all_ints = True
        for option in options:
            if isinstance(option, int):
                continue

            elif isinstance(option, str) and option.isdigit():
                continue

            else:
                all_ints = False
                break

        if all_ints:
            values = []
            for option in options:
                values.append(int(option))
            parameter_type = "int"

        else:
            values = []
            for option in options:
                values.append(str(option))
            parameter_type = "str"

        parameters.append(
            ChoiceParameterConfig(
                name=key,
                values=values,
                is_ordered=is_ordered,
                parameter_type=parameter_type,
            )
        )

    return parameters


def objective_hls_batch(
    parameters_list: list[dict[str, Any]],
) -> list[tuple[dict[str, float], DesignHLSSynthData] | None]:
    """
    Objective function for HLS optimization using Ax - batch version.

    Args:
        parameters_list: List of parameter dictionaries from Ax

    Returns:
        List of tuples (ax dict with fom, synthesis data) or None for failed designs
    """
    global design_space, syn_flow

    # Take a batch of parameters, create the corresponding batch of designs, and run synthesis on that batch.
    # Return both the synth data and the figure of merit in a dictionary for each design.
    # Hints:
    # use design_space.make_design
    # Note that values in configurations for design space.make_design should be strings.
    #
    # use syn_flow.execute_multiple_designs,
    # n_jobs=VITIS_JOBS, timeout=VITIS_TIMEOUT <- Important for parallelism.
    # If the synthesis fails, then nothing is returned for that design.
    # so the number of returned results won't match in that case.
    #
    # You will need to manage the holes, try using design.dir to line things up.
    #
    # You will also need auto_find_synth_report
    # and DesignHLSSynthData.parse_from_synth_report_file
    #
    # Note you should be using the figure_of_merit function here.

    parameters_turned_strings = []
    for params in parameters_list:
        converted_parameters = {}
        for key, value in params.items():
            converted_parameters[key] = str(value)

        parameters_turned_strings.append(converted_parameters)

    designs = design_space.make_designs(parameters_turned_strings)
    print("Number of designs:", len(designs))

    syn_results = syn_flow.execute_multiple_designs(
        designs, n_jobs=VITIS_JOBS, timeout=VITIS_TIMEOUT
    )
    print("Number of synthesis results:", len(syn_results))

    results = []

    for i in range(len(designs)):
        design = designs[i]
        syn_result = syn_results[i]

        if syn_result is None:
            results.append(None)
        else:

            report_file = auto_find_synth_report(design.dir)
            if not report_file:
                results.append(None)
            else:

                try:
                    syn_data = DesignHLSSynthData.parse_from_synth_report_file(
                        report_file
                    )

                    fom = figure_of_merit(syn_data)
                    print(f"Design {design.dir}: fom = {fom}")
                    results.append(({"fom": fom}, syn_data))

                except:
                    results.append(None)

    return results


def track_optimization(
    max_trials: int, batch_size: int = 5
) -> tuple[list[dict], list[float], list[float], list[DesignHLSSynthData | None]]:
    """
    Run HLS optimization and track the running best value at each trial.

    Args:
        max_trials: Maximum number of trials to run
        batch_size: Number of trials to run in parallel

    Returns:
        List of parameter values for each trial
        List of running best values for each trial (float)
        List of of values for each trial (or NaN if failed)
        List of synthesis data for each trial (or None if failed)
    """
    global design_space

    parameters_list = []
    running_best = []
    fom_list = []
    synth_data_list = []

    # AX Optimization setup and managing the optimization loop
    # NOTE: YOU WILL NEED TO BE BATCHING THINGS, DOING THIS ONE AT A TIME IS TOO SLOW!
    #
    # HINTS:
    # Use design_space.choices() and create_ax_parameters.
    # Print progress if you don't want to loose your mind thinking nothing is happening.
    # You might want to use tqdm, with tqdm.trange(max_trials, desc="Trials") as pbar ...
    # pbar.update...
    #
    # If you get back a None you need to handle that. Look at client.mark_trial_failed
    # as well as client.complete_trial.
    #
    # The point here is to use the other two functions.
    #  -> objective_hls_batch and create_ax_parameters

    best_attempt = float("-inf")
    trials_run = 0

    client = Client()
    client.configure_experiment(
        parameters=create_ax_parameters(design_space.choices()),
        name="track_optimization",
    )

    client.configure_optimization(objective="fom")

    with trange(max_trials, desc="Trials") as progress_bar:

        while trials_run < max_trials:

            trials_left = max_trials - trials_run

            true_batch_size = min(batch_size, trials_left)

            trials = client.get_next_trials(true_batch_size)

            batch_params = []
            batch_trials = []

            for trial, params in trials.items():
                batch_params.append(params)
                batch_trials.append(trial)

            results = objective_hls_batch(batch_params)

            for trial_in_batch in range(len(batch_trials)):
                trial = batch_trials[trial_in_batch]
                params_for_trial = batch_params[trial_in_batch]
                result = results[trial_in_batch]

                if result is None:
                    client.mark_trial_failed(trial)
                    fom = float("nan")
                    synth_data = None

                else:
                    raw_data, synth_data = result
                    client.complete_trial(trial, raw_data=raw_data)
                    fom = raw_data["fom"]

                parameters_list.append(params_for_trial)
                fom_list.append(fom)
                synth_data_list.append(synth_data)

                best_attempt = max(best_attempt, fom)
                running_best.append(best_attempt)

                trials_run += 1
                progress_bar.update(1)

    return parameters_list, running_best, fom_list, synth_data_list


def plot_hls_convergence(
    parameters_list: list[dict],
    running_best: list[float],
    fom_list: list[float],
    synth_data_list: list[DesignHLSSynthData | None],
    title: str = "",
) -> None:
    """
    Plot the convergence of HLS optimization.

    Args:
        parameters_list: List of parameter values for each trial
        running_best: List of running best values
        fom_list: List of figure of merit values for each trial
        synth_data_list: List of synthesis data for each trial
    """
    trials = np.arange(1, len(running_best) + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(
        trials,
        running_best,
        "b-",
        linewidth=2,
        marker="o",
        markersize=4,
        label="Running Best FoM",
    )
    plt.plot(trials, fom_list, "rx", markersize=6, label="FoM per Trial")
    plt.legend()
    plt.xlabel("Trial Number")
    plt.ylabel("Best Figure of Merit")
    plt.title(f"HLS Design Space Optimization Convergence - {title}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    filename = f"{title}_hls_optimization_convergence.png"
    plt.savefig(filename)
    print(f"Convergence plot saved as {filename}")

    # Save results to CSV
    csv_filename = f"{title}_hls_optimization_results.csv"
    with open(csv_filename, mode="w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        # Write header: trial, best_fom, fom, all fields from DesignHLSSynthData, then parameter names
        synth_fields = []
        # Find first non-None synth_data to get field names
        for sd in synth_data_list:
            if sd is not None:
                synth_fields = list(sd.__dataclass_fields__.keys())
                break
        # Get all parameter names from parameters_list
        param_fields = set()
        for params in parameters_list:
            param_fields.update(params.keys())
        param_fields = sorted(param_fields)
        header = ["Trial", "Best_FoM", "FoM"] + synth_fields + param_fields
        writer.writerow(header)
        for i, (best_val, fom, synth_data, params) in enumerate(
            zip(running_best, fom_list, synth_data_list, parameters_list), start=1
        ):
            if synth_data is not None:
                synth_values = [getattr(synth_data, f) for f in synth_fields]
            else:
                synth_values = ["" for _ in synth_fields]
            param_values = [params.get(f, "") for f in param_fields]
            writer.writerow([i, best_val, fom] + synth_values + param_values)
    print(f"Results saved as {csv_filename}")


def main(
    work_dir: pathlib.Path,
    max_trials: int = 120,
    batch_size: int = 10,
    design_name: str = "backprop",
    custom_opt_template: pathlib.Path | None = None,
):
    """
    Main function to run HLS design space optimization.
    """
    global design_space, syn_flow

    print("Setting up HLS design space optimization...")

    # Build dataset and get backprop design
    dataset = dataset_machsuite_builder("machsuite_xilinx", work_dir)
    print(f"Dataset: {dataset}")

    print(f"Searching for design: {design_name}")

    chosen = None
    for design in dataset.designs:
        if design.name == design_name:
            chosen = design
            break

    if not chosen:
        print(f"Error: Could not find {design_name} design")
        return

    print(f"Chosen Design: {chosen}")

    # Create design space
    if custom_opt_template:
        print(f"Using custom optimization template: {custom_opt_template}")
        design_space = DesignSpace(
            design=chosen,
            custom_opt_template=custom_opt_template,
        )
    else:
        print("Using built-in optimization template for Vitis HLS")
        design_space = DesignSpace(design=chosen)

    print("Design space choices:")
    pprint.pprint(design_space.choices())

    # Setup synthesis flow
    syn_flow = VitisHLSSynthFlow(vitis_hls_bin=VITIS_HLS_BIN, log_output=True)

    # Run baseline synthesis with default parameters
    print("\n=== Running baseline synthesis ===")
    baseline_designs = design_space.make_designs(
        [{}]
    )  # No choices -> default parameters
    baseline_synthesized = syn_flow.execute_multiple_designs(baseline_designs, n_jobs=1)
    baseline_report = auto_find_synth_report(baseline_synthesized[0].dir)
    baseline_data = DesignHLSSynthData.parse_from_synth_report_file(baseline_report)
    baseline_fom = figure_of_merit(baseline_data)
    print(f"Baseline Figure of Merit (negative area*delay): {baseline_fom:.6f}")
    print(f"Baseline Area*Delay Product: {-baseline_fom:.6f}")
    print(f"Baseline Synth Data:")
    pprint.pprint(baseline_data)

    # Run optimization with parallel batches
    print("\n=== Running optimization ===")
    print(f"Max trials: {max_trials}, Batch size: {batch_size}")
    print("This may take a while...")
    (
        parameters_list,
        running_best,
        fom_list,
        synth_data_list,
    ) = track_optimization(max_trials=max_trials, batch_size=batch_size)

    # Plot and save results
    plot_hls_convergence(
        parameters_list, running_best, fom_list, synth_data_list, title=f"{design_name}"
    )

    print(f"\n=== Optimization Results ===")
    print(f"Final best Figure of Merit (negative area*delay): {running_best[-1]:.6f}")
    print(f"Final best Area*Delay Product: {-running_best[-1]:.6f}")
    if baseline_synthesized:
        improvement = (running_best[-1] - baseline_fom) / abs(baseline_fom) * 100
        print(f"Improvement over baseline: {improvement:.2f}%")


if __name__ == "__main__":
    design = "backprop"  # Default design to optimize
    custom_template = pathlib.Path.cwd() / "backprop_opt_template.tcl"
    max_trials = 60  # Adjust if this is too slow.
    batch_size = 6

    # If you want to look at the temp directory, you can set delete=False
    # you can check HLS logs and reports there.
    # Just delete stuff manually after you're done
    with tempfile.TemporaryDirectory(prefix="HLS_factory", delete=True) as temp_dir:
        work_dir = pathlib.Path(temp_dir)
        print(f"Using temporary work directory: {work_dir}")
        main(
            work_dir=work_dir,
            max_trials=max_trials,
            batch_size=batch_size,
            design_name=design,
            custom_opt_template=custom_template,
        )
