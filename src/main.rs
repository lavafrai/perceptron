use crate::math::matrix::Matrix;
use crate::nn::activation::Activation;
use crate::nn::augmenter::ImageAugmenter;
use crate::nn::nn::NeuralNetwork;
use crate::ui::app::UiApp;
use eframe::egui;
use num_traits::{Float, FromPrimitive};
use std::fmt::{Debug, Display};
use std::io;
use std::io::Write;
use std::time::Instant;

mod math;
mod file;
mod util;
mod nn;
mod ui;


fn main() {
    let nn: NeuralNetwork<f32> = NeuralNetwork::input(28 * 28)
        .dense(100, Activation::Sigmoid)
        .dense(10, Activation::Sigmoid)
        .build();

    let nn = train_neural_network(nn);
    test_neural_network(&nn);

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([600.0, 500.0]),
        ..Default::default()
    };
    let app = UiApp::new(nn);
    eframe::run_native(
        "Neural Network Digit Recognizer",
        options,
        Box::new(|_cc| Ok(Box::new(app))),
    ).unwrap();
}

fn augment_dataset<T: Float + FromPrimitive + Copy>(
    dataset: Vec<(Matrix<T>, u8)>,
    augmenter: &ImageAugmenter,
    augmentations_per_image: usize,
) -> Vec<(Matrix<T>, u8)> {
    let mut augmented_data = Vec::new();

    for (img, label) in dataset.iter() {
        augmented_data.push((img.clone(), *label));

        for _ in 0..augmentations_per_image {
            let augmented_img = augmenter.apply_random_augmentation(img);
            augmented_data.push((augmented_img, *label));
        }
    }

    augmented_data

}

fn train_neural_network<T: Float + Debug + FromPrimitive + Display>(mut nn: NeuralNetwork<T>) -> NeuralNetwork<T> {
    println!("Loading dataset...");
    let dataset = load_dataset(
        "train-images.idx3-ubyte",
        "train-labels.idx1-ubyte",
    );

    println!("Augmenting dataset...");
    let augmenter = ImageAugmenter::new(28, 28);
    let dataset = augment_dataset(dataset, &augmenter, 2);

    println!("Building neural network...");

    let epochs = 7;
    for epoch in 0..epochs {
        println!("=== Epoch {}/{} ===", epoch + 1, epochs);

        let mut epoch_loss = T::zero();
        let mut epoch_correct = 0;
        let total_samples = dataset.len();
        let epoch_start = Instant::now();
        let mut last_print = 0;

        for (i, (input, label)) in dataset.iter().enumerate() {
            let mut target = Matrix::new(10, 1, T::zero());
            target.set(*label as usize, 0, T::one());
            let (loss, correct) = nn.train(input, &target, T::from(0.1).unwrap());

            epoch_loss = epoch_loss + loss;
            if correct {
                epoch_correct += 1;
            }

            let time_elapsed = epoch_start.elapsed().as_secs_f32();
            if time_elapsed as u32 > last_print {
                last_print = time_elapsed as u32;
                let current_acc = (epoch_correct as f32 / (i + 1) as f32) * 100.0;
                let current_avg_loss = epoch_loss / T::from(i + 1).unwrap();
                let epoch_progress = (i + 1) as f32 / total_samples as f32 * 100.0;
                let images_per_sec = (i + 1) as f32 / time_elapsed;

                print!("\r{:.2} im/s | {:.1}% | Images: {:5}/{} | Loss: {:.4} | Acc: {:.2}%", images_per_sec, epoch_progress, i + 1, total_samples, current_avg_loss, current_acc);

                io::stdout().flush().unwrap();
            }
        }
        let epoch_duration = epoch_start.elapsed().as_secs_f32();
        let epoch_avg_loss = epoch_loss / T::from(total_samples).unwrap();
        let epoch_acc = (epoch_correct as f32 / total_samples as f32) * 100.0;
        println!("\nEpoch {} completed in {:.2} seconds | Avg Loss: {:.4} | Acc: {:.2}%", epoch + 1, epoch_duration, epoch_avg_loss, epoch_acc);
    }
    
    nn
}

fn test_neural_network<T: Float + Debug + FromPrimitive>(nn: &NeuralNetwork<T>) {
    println!("Loading test dataset...");
    let testset = load_dataset(
        "t10k-images.idx3-ubyte",
        "t10k-labels.idx1-ubyte",
    );

    println!("Testing neural network...");
    let mut correct = 0;
    for (input, label) in testset.iter() {
        let output = nn.predict(input);
        let predicted_digit = output.argmax().0;
        if predicted_digit as u8 == *label {
            correct += 1;
        }
    }

    let accuracy = (correct as f32 / testset.len() as f32) * 100.0;
    println!("Test Accuracy: {:.2}%", accuracy);
}

fn load_dataset<T: Float + Debug + FromPrimitive + Copy>(
    dataset_path: &str,
    labels_path: &str,
) -> Vec<(Matrix<T>, u8)> {
    let dataset: Vec<Matrix<u8>> = file::idx::read_idx3_file(dataset_path)
        .unwrap()
        .iter()
        .map(|x| x.flatten())
        .collect();

    let dataset: Vec<Matrix<T>> = dataset
        .iter()
        .map(|x| {
            let mut m = Matrix::new(x.rows, x.cols, T::zero());
            for r in 0..x.rows {
                for c in 0..x.cols {
                    let d = T::from(255.0).unwrap();
                    let val = T::from(x.get(r, c)).unwrap().div(d);
                    m.set(r, c, val);
                }
            }
            m
        })
        .collect();

    let labelset = file::idx::read_idx1_file(labels_path)
        .unwrap();

    let data: Vec<(Matrix<T>, u8)> = dataset
        .into_iter()
        .zip(labelset.into_iter())
        .collect();

    data
}