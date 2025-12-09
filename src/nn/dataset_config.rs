#[derive(Clone)]
pub struct DatasetConfig {
    pub train_images: String,
    pub train_labels: String,
    pub test_images: String,
    pub test_labels: String,
}

impl DatasetConfig {
    pub fn mnist() -> Self {
        Self {
            train_images: "train-images.idx3-ubyte".to_string(),
            train_labels: "train-labels.idx1-ubyte".to_string(),
            test_images: "t10k-images.idx3-ubyte".to_string(),
            test_labels: "t10k-labels.idx1-ubyte".to_string(),
        }
    }

    pub fn emnist_letters() -> Self {
        Self {
            train_images: "emnist-letters-train-images-idx3-ubyte".to_string(),
            train_labels: "emnist-letters-train-labels-idx1-ubyte".to_string(),
            test_images: "emnist-letters-test-images-idx3-ubyte".to_string(),
            test_labels: "emnist-letters-test-labels-idx1-ubyte".to_string(),
        }
    }

    pub fn custom(train_images: &str, train_labels: &str, test_images: &str, test_labels: &str) -> Self {
        Self {
            train_images: train_images.to_string(),
            train_labels: train_labels.to_string(),
            test_images: test_images.to_string(),
            test_labels: test_labels.to_string(),
        }
    }
}
