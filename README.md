# Bayesian Optimization for HLS Design Space Exploration

Bayesian optimization applied to High-Level Synthesis (HLS) pragma tuning using [Optuna](https://optuna.org/) and [Ax](https://ax.dev/).

## Overview

High-Level Synthesis tools like Vitis HLS allow hardware designers to write C/C++ code and synthesize it into RTL. However, getting optimal performance requires careful tuning of compiler pragmas (loop pipelining, unrolling, array partitioning).

This project demonstrates how Bayesian optimization can automate this process, finding optimal pragma configurations that minimize area × delay.

## Features

- **Multi-library comparison**: Side-by-side implementations using Optuna and Ax (Facebook's BoTorch-based library)
- **Convergence analysis**: Track and visualize how quickly each optimizer finds good solutions
- **HLS integration**: Full pipeline for optimizing real HLS designs using the HLSFactory framework
- **Batch evaluation**: Parallel synthesis runs for efficient design space exploration

## Project Structure

```
├── examples/
│   ├── example_optuna.py      # Optuna API demo on 1D/2D functions
│   └── example_ax.py          # Ax API demo on 1D/2D functions
├── benchmarks/
│   ├── optimize_optuna.py     # 1D and 10D optimization with Optuna
│   ├── optimize_ax.py         # 1D and 10D optimization with Ax
│   ├── convergence_optuna.py  # Convergence analysis with Optuna
│   ├── convergence_ax.py      # Convergence analysis with Ax
│   └── test_functions.py      # Benchmark test functions
├── hls/
│   ├── optimize_hls.py        # HLS design space optimization
│   ├── hls_utils.py           # HLSFactory integration utilities
│   └── backprop_opt_template.tcl  # HLS pragma template
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/yourusername/bayesian-hls-optimizer.git
cd bayesian-hls-optimizer
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

For HLS optimization, you'll also need:
- Xilinx Vitis HLS 2023.1+
- [HLSFactory](https://github.com/sharc-lab/HLSFactory)

## Usage

### Basic Examples

```bash
# Run Optuna example with visualization
python examples/example_optuna.py --plot

# Run Ax example
python examples/example_ax.py --plot
```

### Benchmark Optimization

```bash
# Optimize 1D and 10D test functions
python benchmarks/optimize_optuna.py
python benchmarks/optimize_ax.py

# Compare convergence rates
python benchmarks/convergence_optuna.py
python benchmarks/convergence_ax.py
```

### HLS Design Optimization

```bash
# Optimize HLS pragmas for backprop design
python hls/optimize_hls.py
```

This will:
1. Run baseline synthesis
2. Use Bayesian optimization to explore pragma configurations
3. Output convergence plots and a CSV with all evaluated designs

## HLS Optimization Details

The optimizer tunes these pragma types:
- **Array partitioning**: Factor and type (cyclic/block)
- **Loop pipelining**: Enable/disable per loop
- **Loop unrolling**: Unroll factors per loop

The objective function minimizes area × delay, where:
- Area = LUT/10k + FF/15k + DSP/100 + BRAM/50
- Delay = latency / 1,000,000

## Results

Typical improvements over unoptimized baseline:
- 20-50% reduction in area × delay product
- Convergence within 50-100 trials

## References

- [HLSFactory](https://github.com/sharc-lab/HLSFactory) - Framework for HLS benchmarking
- [MachSuite](https://github.com/breagen/MachSuite) - HLS benchmark suite
- [Optuna](https://optuna.org/) - Hyperparameter optimization framework
- [Ax](https://ax.dev/) - Adaptive experimentation platform
