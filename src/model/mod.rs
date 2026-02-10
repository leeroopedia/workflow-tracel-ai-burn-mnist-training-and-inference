//! CNN model architecture for MNIST digit classification.
//!
//! Defines a simple convolutional neural network with two conv layers,
//! adaptive average pooling, dropout, and two fully connected layers.
//! The model is generic over Burn's Backend trait, making it device-agnostic.

use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig},
        Dropout, DropoutConfig, Linear, LinearConfig, Relu,
    },
    prelude::*,
};

/// CNN model for MNIST classification.
///
/// Architecture:
/// - Conv2d(1, 8, 3x3) -> Dropout -> Conv2d(8, 16, 3x3) -> Dropout -> ReLU
/// - AdaptiveAvgPool2d(8, 8) -> Flatten
/// - Linear(1024, hidden_size) -> Dropout -> ReLU
/// - Linear(hidden_size, num_classes)
#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    conv1: Conv2d<B>,
    conv2: Conv2d<B>,
    pool: AdaptiveAvgPool2d,
    dropout: Dropout,
    linear1: Linear<B>,
    linear2: Linear<B>,
    activation: Relu,
}

/// Configuration for the MNIST model.
///
/// # Fields
/// - `num_classes`: Number of output classes (10 for MNIST digits)
/// - `hidden_size`: Width of the hidden fully connected layer
/// - `dropout`: Dropout probability (default: 0.5)
#[derive(Config, Debug)]
pub struct ModelConfig {
    pub num_classes: usize,
    pub hidden_size: usize,
    #[config(default = "0.5")]
    pub dropout: f64,
}

impl ModelConfig {
    /// Initialize the model with the given configuration on the specified device.
    ///
    /// # Arguments
    /// * `device` - The device to allocate tensors on
    ///
    /// # Returns
    /// An initialized `Model<B>` ready for training or inference.
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
        Model {
            conv1: Conv2dConfig::new([1, 8], [3, 3]).init(device),
            conv2: Conv2dConfig::new([8, 16], [3, 3]).init(device),
            pool: AdaptiveAvgPool2dConfig::new([8, 8]).init(),
            activation: Relu::new(),
            linear1: LinearConfig::new(16 * 8 * 8, self.hidden_size).init(device),
            linear2: LinearConfig::new(self.hidden_size, self.num_classes).init(device),
            dropout: DropoutConfig::new(self.dropout).init(),
        }
    }
}

impl<B: Backend> Model<B> {
    /// Run a forward pass through the model.
    ///
    /// # Arguments
    /// * `images` - Input tensor of shape `[batch_size, 28, 28]`
    ///
    /// # Returns
    /// Output logits of shape `[batch_size, num_classes]`
    pub fn forward(&self, images: Tensor<B, 3>) -> Tensor<B, 2> {
        let [batch_size, height, width] = images.dims();

        // Add channel dimension: [batch_size, 1, height, width]
        let x = images.reshape([batch_size, 1, height, width]);

        let x = self.conv1.forward(x); // [batch_size, 8, _, _]
        let x = self.dropout.forward(x);
        let x = self.conv2.forward(x); // [batch_size, 16, _, _]
        let x = self.dropout.forward(x);
        let x = self.activation.forward(x);

        let x = self.pool.forward(x); // [batch_size, 16, 8, 8]
        let x = x.reshape([batch_size, 16 * 8 * 8]);
        let x = self.linear1.forward(x);
        let x = self.dropout.forward(x);
        let x = self.activation.forward(x);

        self.linear2.forward(x) // [batch_size, num_classes]
    }
}
