//! Model loading and single-item inference.
//!
//! Loads a trained model from disk using `CompactRecorder`, preprocesses
//! a single MNIST test image with the same batcher used during training,
//! and outputs the predicted digit class.

use crate::{data::MnistBatcher, training::TrainingConfig};
use burn::{
    data::{dataloader::batcher::Batcher, dataset::vision::MnistItem},
    prelude::*,
    record::{CompactRecorder, Recorder},
};

/// Run inference on a single MNIST item using a trained model.
///
/// # Arguments
/// * `artifact_dir` - Directory containing the saved model and config
/// * `device` - Compute device to use
/// * `item` - A single MNIST test item to classify
///
/// # Process
/// 1. Loads `TrainingConfig` from `{artifact_dir}/config.json`
/// 2. Loads model weights from `{artifact_dir}/model` via `CompactRecorder`
/// 3. Reconstructs the model architecture and loads weights
/// 4. Normalizes the input image using `MnistBatcher`
/// 5. Runs forward pass and extracts predicted class via argmax
///
/// # Panics
/// Panics if the config or model files do not exist. Run training first.
pub fn infer<B: Backend>(artifact_dir: &str, device: B::Device, item: MnistItem) {
    let config = TrainingConfig::load(format!("{artifact_dir}/config.json"))
        .expect("Config should exist for the model; run train first");
    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model should exist; run train first");

    let model = config.model.init::<B>(&device).load_record(record);

    let label = item.label;
    let batcher = MnistBatcher::default();
    let batch = batcher.batch(vec![item], &device);
    let output = model.forward(batch.images);
    let predicted = output.argmax(1).flatten::<1>(0, 1).into_scalar();

    println!("Predicted {predicted} Expected {label}");
}
