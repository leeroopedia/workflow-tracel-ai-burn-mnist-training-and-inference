//! MNIST data pipeline with batching and normalization.
//!
//! Implements the `Batcher` trait to transform raw MNIST items into
//! normalized, batched tensors suitable for model input. Uses standard
//! MNIST normalization constants (mean=0.1307, std=0.3081).

use burn::{
    data::{dataloader::batcher::Batcher, dataset::vision::MnistItem},
    prelude::*,
};

/// Batcher that converts raw MNIST items into normalized tensor batches.
#[derive(Clone, Default)]
pub struct MnistBatcher {}

/// A batch of MNIST data ready for model consumption.
///
/// # Fields
/// - `images`: Float tensor of shape `[batch_size, 28, 28]`, normalized
/// - `targets`: Integer tensor of shape `[batch_size]` with class labels (0-9)
#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub images: Tensor<B, 3>,
    pub targets: Tensor<B, 1, Int>,
}

impl<B: Backend> Batcher<B, MnistItem, MnistBatch<B>> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItem>, device: &B::Device) -> MnistBatch<B> {
        let images = items
            .iter()
            .map(|item| TensorData::from(item.image).convert::<B::FloatElem>())
            .map(|data| Tensor::<B, 2>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, 28, 28]))
            // Normalize: scale to [0,1] then standardize with MNIST statistics
            // mean=0.1307, std=0.3081 (from PyTorch MNIST example)
            .map(|tensor| ((tensor / 255) - 0.1307) / 0.3081)
            .collect();

        let targets = items
            .iter()
            .map(|item| {
                Tensor::<B, 1, Int>::from_data(
                    [(item.label as i64).elem::<B::IntElem>()],
                    device,
                )
            })
            .collect();

        let images = Tensor::cat(images, 0);
        let targets = Tensor::cat(targets, 0);

        MnistBatch { images, targets }
    }
}
