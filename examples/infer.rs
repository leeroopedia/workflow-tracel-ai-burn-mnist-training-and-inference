//! Run inference using a previously trained MNIST model.
//!
//! Usage:
//!     cargo run --example infer --release
//!     cargo run --example infer --release -- --artifact-dir path/to/artifacts --image-index 100
//!
//! Loads a trained model from the artifact directory and classifies
//! a single MNIST test image.

#![recursion_limit = "131"]

use burn::{backend::WebGpu, data::dataset::Dataset};
use burn_mnist::inference;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let mut artifact_dir = "target/mnist-guide".to_string();
    let mut image_index: usize = 42;

    // Simple argument parsing
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--artifact-dir" => {
                i += 1;
                if i < args.len() {
                    artifact_dir = args[i].clone();
                }
            }
            "--image-index" => {
                i += 1;
                if i < args.len() {
                    image_index = args[i].parse().expect("image-index must be a number");
                }
            }
            "--help" | "-h" => {
                println!("MNIST Inference");
                println!();
                println!("Usage: cargo run --example infer --release [OPTIONS]");
                println!();
                println!("Options:");
                println!("  --artifact-dir <DIR>    Directory with trained model (default: target/mnist-guide)");
                println!("  --image-index <N>       MNIST test image index (default: 42)");
                println!("  --help, -h              Show this help message");
                return;
            }
            _ => {
                eprintln!("Unknown argument: {}", args[i]);
                std::process::exit(1);
            }
        }
        i += 1;
    }

    type MyBackend = WebGpu<f32, i32>;
    let device = burn::backend::wgpu::WgpuDevice::default();

    println!("Loading model from: {artifact_dir}");
    println!("Classifying test image #{image_index}");
    inference::infer::<MyBackend>(
        &artifact_dir,
        device,
        burn::data::dataset::vision::MnistDataset::test()
            .get(image_index)
            .unwrap(),
    );
}
