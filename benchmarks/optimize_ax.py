from test_functions import function_1d, function_10d

# --- Goal is to find the minimum of the function_1d and function_10d ---
# function_1d signature:
# def function_1d(x: float) -> float:
# function_10d signature:
# def function_10d(x: list[float]) -> float:
# Domain is defined as (-10, 10) for all dimensions.

# Import ax.
from ax import Client, RangeParameterConfig


def optimize_1d(n_trials: int) -> dict[str, float | list[float]]:
    """
    Optimize the 1D function.
    """

    # Implement in ax.
    def objective_1d(parameters):
        x = parameters["x"]
        value = function_1d(x)
        return {"objective": value}

    client = Client()
    client.configure_experiment(
        parameters=[
            RangeParameterConfig(name="x", parameter_type="float", bounds=(-10.0, 10.0))
        ],
        name="optimize_1d",
    )
    client.configure_optimization(objective="-objective")

    best_value = float("inf")
    best_parameters = None

    for _ in range(n_trials):
        trials = client.get_next_trials(1)
        for trial_index, trial_params in trials.items():
            result = objective_1d(trial_params)
            client.complete_trial(trial_index, result)

            if result["objective"] < best_value:
                best_value = result["objective"]
                best_parameters = trial_params

    return {
        "best_parameters": [best_parameters["x"]],
        "best_value": best_value,
    }


def optimize_10d(n_trials: int) -> dict[str, float | list[float]]:
    """
    Optimize the 10D function.
    """

    # Implement in ax.
    def objective_10d(parameters: dict[str, float]) -> dict[str, float]:
        x = []
        for i in range(10):
            key = f"x{i}"
            x.append(parameters[key])
        value = function_10d(x)
        return {"objective": value}

    parameters = []

    for i in range(10):
        param_name = f"x{i}"
        param_config = RangeParameterConfig(
            name=param_name, parameter_type="float", bounds=(-10.0, 10.0)
        )
        parameters.append(param_config)

    client = Client()
    client.configure_experiment(
        parameters=parameters,
        name="optimize_10d",
    )
    client.configure_optimization(objective="-objective")  # Minimize

    best_value = float("inf")
    best_parameters_found = None
    for _ in range(n_trials):
        trials = client.get_next_trials(1)
        for trial_index, trial_params in trials.items():
            result = objective_10d(trial_params)
            client.complete_trial(trial_index, result)
            if result["objective"] < best_value:
                best_value = result["objective"]
                best_parameters_found = trial_params

    best_parameters = []

    for i in range(10):
        best_parameters.append(best_parameters_found[f"x{i}"])

    return {
        "best_parameters": best_parameters,
        "best_value": best_value,
    }


def main():
    """
    Main function to run the optimization.
    """
    print("Starting optimization for 1D and 10D functions...")
    result_1d = optimize_1d(n_trials=15)
    print("Starting optimization for 10D function...")
    result_10d = optimize_10d(n_trials=40)
    print("1D Optimization Result:")
    print("Best Parameters:", result_1d["best_parameters"])
    print("Best Value:", result_1d["best_value"])
    print("")
    print("10D Optimization Result:")
    print("Best Parameters:", result_10d["best_parameters"])
    print("Best Value:", result_10d["best_value"])


if __name__ == "__main__":
    main()
