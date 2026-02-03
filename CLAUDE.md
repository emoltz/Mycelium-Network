# CLAUDE.md

This file provides guidance for AI assistants working with the Mycelium-Network codebase.

## Project Overview

Mycelium-Network is an early-stage research prototype that simulates a neural network architecture inspired by biological fungal mycelium networks. Each node in a graph is an independent neural network (representing a hypha), and nodes communicate by propagating signals through graph edges. The system uses collective backpropagation to train all nodes simultaneously.

**Core idea:** Distributed neural computation over a random graph topology, where each node aggregates neighbor signals, processes them through its own neural network, and learns via a shared loss objective.

## Tech Stack

- **Language:** Python 3.13
- **Deep Learning:** PyTorch 2.6.0
- **Graph Processing:** NetworkX 3.4.2
- **Numerical Computing:** NumPy 2.2.2
- **IDE:** PyCharm (project name: "mushrooms")

## Repository Structure

```
Mycelium-Network/
├── main.py              # Entire application (single file)
├── requirements.txt     # Python dependencies (pinned versions)
├── .gitignore           # Python + JetBrains ignore rules
└── .idea/               # JetBrains IDE configuration
```

This is a single-file project. All logic lives in `main.py`.

## Architecture

### main.py Components

1. **`MyceliumNode(nn.Module)`** (lines 8-16) — A PyTorch module representing one node. Contains a single linear layer with ReLU activation. Input and output sizes match `vec_size`.

2. **`create_mycelium_network(num_nodes, connection_prob, vec_size)`** (lines 19-37) — Builds an Erdos-Renyi random graph via NetworkX, then attaches a `MyceliumNode` model and an Adam optimizer (lr=0.01) to each graph node.

3. **`simulate_mycelium_network(G, num_iterations, vec_size)`** (lines 40-98) — Runs the simulation loop:
   - **Forward pass:** Each node aggregates neighbor outputs (averaging), using random vectors for neighbors not yet computed in this iteration. Processes the aggregated input through its neural network.
   - **Loss computation:** MSE loss against a zero-vector target, summed across all nodes.
   - **Backward pass:** Single `total_loss.backward()` call propagates gradients through all nodes collectively.
   - **Optimizer step:** Each node's Adam optimizer updates its own parameters independently.

4. **Main block** (lines 101-107) — Creates a 20-node network with 20% connection probability and vector size 10, then simulates for 50 iterations.

### Key Design Patterns

- **Per-node models and optimizers** stored as NetworkX node attributes (`G.nodes[node]['model']`, `G.nodes[node]['optimizer']`)
- **Collective backpropagation** — all node losses are summed before a single `.backward()` call, so gradient flow crosses node boundaries
- **Self-supervised placeholder loss** — MSE against zero vectors (intended to be replaced with meaningful objectives)

## Running the Project

```bash
# Install dependencies
pip install -r requirements.txt

# Run the simulation
python main.py
```

Output is printed to stdout: one line per iteration showing the average loss across all nodes.

## Development Commands

| Task | Command |
|------|---------|
| Install dependencies | `pip install -r requirements.txt` |
| Run simulation | `python main.py` |
| Freeze dependencies | `pip freeze > requirements.txt` |

There is no build system, test suite, linter, formatter, or CI/CD pipeline configured.

## Code Conventions

- **Naming:** PascalCase for classes, snake_case for functions and variables
- **Docstrings:** Functions use triple-quote docstrings describing parameters and behavior
- **Comments:** Inline comments explain algorithm steps and design choices
- **Formatting:** PEP 8 style (consistent spacing, blank lines between top-level definitions)
- **Imports:** Standard library style grouping (torch imports, then networkx)

## Configuration

All configuration is hardcoded in `main.py`. Key parameters:

| Parameter | Default | Used Value | Location |
|-----------|---------|------------|----------|
| `num_nodes` | — | 20 | `main.py:104` |
| `connection_prob` | 0.1 | 0.2 | `main.py:104` |
| `vec_size` | 10 | 10 | `main.py:104` |
| `num_iterations` | 100 | 50 | `main.py:107` |
| `lr` (Adam) | — | 0.01 | `main.py:33` |

## Testing

No test infrastructure exists. There are no test files, no pytest configuration, and no CI pipeline.

## What Does Not Exist (Yet)

- README.md
- Tests or test framework
- CLI argument parsing (all params hardcoded)
- Configuration files (no .env, YAML, etc.)
- Logging (uses `print()`)
- Type hints beyond PyTorch's own
- Packaging (no setup.py, pyproject.toml)
- Docker / containerization
- CI/CD pipeline
- GPU/device selection (runs on CPU by default via PyTorch defaults)

## Working With This Code

When making changes:

- The project is a research prototype — keep things simple and experimental
- All code is in `main.py`; if the project grows, consider splitting into modules (e.g., `models.py`, `network.py`, `simulation.py`)
- When adding dependencies, pin versions in `requirements.txt`
- The zero-vector loss target is a placeholder — any meaningful objective function can replace it
- Node processing order within an iteration affects results since earlier nodes use random vectors for not-yet-computed neighbors
- The graph topology is random and regenerated each run (no seed is set), so results are non-deterministic
