# SigTPP minimal

A standalone PyTorch example of unconditional generation for unmarked event sequences on `[0, T]`.

[demo.ipynb](demo.ipynb) fits SigTPP by matching expected path signatures. It uses inhomogeneous Poisson data, the merged event times from a three-node Hawkes process, and Taxi event times. The notebook compares generated sequences with the held-out data.

## Run the demo

The tested setup is **Python 3.8 with Torch 1.9**. From the repository root:

```bash
python -m pip install -r sigtpp_minimal/requirements.txt
jupyter notebook sigtpp_minimal/demo.ipynb
```

Run all cells in order. The notebook uses CUDA if available. On CPU, lower `BATCH` and `STEPS` in the settings cell to shorten the run. The defaults are 10,000 samples per step and 2,000 steps.

This environment is separate from the full paper setup (Torch 1.12.1 with Signatory) in the [main README](../README.md).

The notebook generates Poisson and Hawkes data in memory. It reads Taxi splits from `data/easytpp/taxi/{train,validation,test}.pt` or fetches missing splits from the pinned Hugging Face revision.

## Dependencies

The model and synthetic data helpers need only Torch and Python's standard library. [signature.py](signature.py) computes differentiable signatures directly in Torch.

The notebook needs `datasets` to fetch missing Taxi splits. Plots use LaTeX labels when `latex` and `dvipng` are on `PATH` and Matplotlib text otherwise. To use Matplotlib text, set `USE_LATEX = False` in [plots.py](plots.py) and rerun the imports cell.
