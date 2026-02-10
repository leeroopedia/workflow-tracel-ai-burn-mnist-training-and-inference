//! Train a CNN on MNIST and run inference on a test sample.
//!
//! Usage:
//!     cargo run --example train --release
//!
//! This example trains the model for 10 epochs using the Wgpu backend,
//! saves the trained model to `target/mnist-guide`, then runs inference
//! on test image #42 to verify the trained model.

#![recursion_limit = "131"]

use burn::{
    backend::{Autodiff, WebGpu},
    data::dataset::Dataset,
    optim::AdamConfig,
};
use burn_mnist::{
    inference,
    model::ModelConfig,
    training::{self, TrainingConfig},
};

fn main() {
    type MyBackend = WebGpu<f32, i32>;
    type MyAutodiffBackend = Autodiff<MyBackend>;

    let device = burn::backend::wgpu::WgpuDevice::default();
    let artifact_dir = "target/mnist-guide";

    // Train the model
    println!("Starting MNIST training...");
    training::train::<MyAutodiffBackend>(
        artifact_dir,
        TrainingConfig::new(ModelConfig::new(10, 512), AdamConfig::new()),
        device.clone(),
    );
    println!("Training complete. Artifacts saved to: {artifact_dir}");

    // Run inference on a test sample
    println!("\nRunning inference on test image #42...");
    inference::infer::<MyBackend>(
        artifact_dir,
        device,
        burn::data::dataset::vision::MnistDataset::test()
            .get(42)
            .unwrap(),
    );
}
