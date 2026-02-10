//! Burn MNIST Training and Inference
//!
//! A complete pipeline for training a CNN on the MNIST handwritten digit dataset
//! using the Burn deep learning framework, and running inference on the trained model.
//!
//! # Modules
//! - [`model`]: CNN architecture definition and configuration
//! - [`data`]: MNIST data pipeline with batching and normalization
//! - [`training`]: Training loop configuration and supervised training orchestration
//! - [`inference`]: Model loading and single-item prediction

pub mod data;
pub mod inference;
pub mod model;
pub mod training;
