# Burn MNIST Training and Inference

> Train a convolutional neural network on MNIST handwritten digits and run inference, all in Rust using the Burn deep learning framework.

## Overview

### What is this?

A complete, end-to-end example of training an image classifier from scratch in Rust. It uses the [Burn](https://burn.dev) deep learning framework to define a CNN model, train it on the MNIST handwritten digit dataset (70,000 images of digits 0-9), and then load the trained model to classify new images.

### Why use this?

If you want to train a neural network entirely in Rust without Python dependencies, this workflow shows you how. Burn provides a PyTorch-like API with compile-time backend selection, meaning the same code runs on CPU, GPU (via Vulkan/WebGPU/CUDA), or even WebAssembly. This example serves as the canonical starting point for learning Burn's training pipeline.

### When to use this?

Use this workflow when you want to:
- Learn how Burn's training pipeline works (model definition, data loading, training loop, inference)
- Train a simple image classifier from scratch in Rust
- Experiment with different backends (CPU vs GPU) using the same codebase
- Build a reference implementation to extend for your own models

**Example use cases:**
- Learning the Burn framework by following a complete training-to-inference pipeline
- Benchmarking Burn's performance across different backends (NdArray, Wgpu, LibTorch)
- Using as a template for your own CNN-based image classification projects

---

## Quick Start

### Prerequisites

- **Rust** 1.75+ (install via [rustup](https://rustup.rs/))
- **GPU (optional)**: Vulkan-capable GPU for the default Wgpu backend. Falls back to CPU if unavailable.

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-tracel-ai-burn-mnist-training-and-inference.git
cd workflow-tracel-ai-burn-mnist-training-and-inference
```

### Basic Usage

```bash
# Train the model and run inference (default: Wgpu backend)
cargo run --example train --release

# Run inference on a previously trained model
cargo run --example infer --release

# Run inference on a specific test image
cargo run --example infer --release -- --image-index 100
```

The MNIST dataset is downloaded automatically on first run.

---

## Project Structure

```
workflow-tracel-ai-burn-mnist-training-and-inference/
├── README.md
├── Cargo.toml                  # Rust dependencies and feature flags
├── config/
│   ├── default.json            # Default training hyperparameters
│   └── quick.json              # Fast training config (2 epochs)
├── src/
│   ├── lib.rs                  # Library root - re-exports all modules
│   ├── model/
│   │   └── mod.rs              # CNN architecture (Conv2d, Linear, etc.)
│   ├── data/
│   │   └── mod.rs              # MNIST data pipeline and batch normalization
│   ├── training/
│   │   └── mod.rs              # Training loop, config, TrainStep/InferenceStep
│   └── inference/
│       └── mod.rs              # Model loading and single-item prediction
├── examples/
│   ├── train.rs                # Training + inference entry point
│   └── infer.rs                # Standalone inference entry point
└── .gitignore
```

**Why this structure?**

The code is organized by responsibility following Rust library conventions. Each module (`model`, `data`, `training`, `inference`) handles a distinct concern, making it easy to modify one part without touching others. The `examples/` directory provides runnable entry points, while `src/` contains the reusable library code. Configuration files are separated into `config/` so hyperparameters can be adjusted without code changes.

---

## Configuration

Training hyperparameters are defined in `TrainingConfig` and passed programmatically. Reference configurations are provided in `config/`:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `num_classes` | Number of output classes | `10` |
| `hidden_size` | Hidden layer width in the FC layers | `512` |
| `dropout` | Dropout probability | `0.5` |
| `num_epochs` | Number of training epochs | `10` |
| `batch_size` | Samples per training batch | `64` |
| `num_workers` | Data loading worker threads | `4` |
| `seed` | Random seed for reproducibility | `42` |
| `learning_rate` | Adam optimizer learning rate | `1e-4` |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Train the Model

```bash
cargo run --example train --release
```

This will:
1. Download the MNIST dataset (~11 MB, cached after first download)
2. Train a CNN for 10 epochs with accuracy and loss metrics
3. Save the trained model to `target/mnist-guide/model`
4. Save the training config to `target/mnist-guide/config.json`
5. Run inference on test image #42 to verify the model

#### 2. Run Inference

After training, classify any MNIST test image:

```bash
# Default: test image #42
cargo run --example infer --release

# Specify a different image
cargo run --example infer --release -- --image-index 0

# Specify a custom artifact directory
cargo run --example infer --release -- --artifact-dir path/to/artifacts
```

### Backend Selection

The same code runs on different compute backends via Cargo feature flags:

```bash
# Default: Wgpu (GPU via Vulkan/WebGPU, falls back to CPU)
cargo run --example train --release

# CPU-only via NdArray
cargo run --example train --release --no-default-features --features ndarray

# PyTorch C++ backend (requires libtorch)
cargo run --example train --release --no-default-features --features tch-cpu
```

### Model Architecture

The CNN architecture:

```
Input [batch, 28, 28]
  → Conv2d(1→8, 3×3) → Dropout → Conv2d(8→16, 3×3) → Dropout → ReLU
  → AdaptiveAvgPool2d(8×8) → Flatten
  → Linear(1024→512) → Dropout → ReLU
  → Linear(512→10) → Output logits
```

---

## Development

### Building

```bash
cargo build --release
```

### Running Tests

```bash
cargo test
```

### Code Style

This project follows standard Rust formatting:

```bash
cargo fmt --check
cargo clippy
```

---

## References

- [Burn Framework](https://burn.dev) — The Rust deep learning framework used in this project
- [Burn Book: Basic Workflow Guide](https://burn.dev/book/basic-workflow) — Official tutorial this workflow is based on
- [Burn GitHub Repository](https://github.com/tracel-ai/burn) — Source code and additional examples
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/) — The handwritten digit dataset

---

## License

This project is dual-licensed under either:

- [MIT License](https://opensource.org/licenses/MIT)
- [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0)

at your option.
