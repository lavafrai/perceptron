use std::fmt::Debug;
use num_traits::{Float, FromPrimitive};
use crate::math::matrix::Matrix;
use crate::nn::activation::Activation;
use crate::nn::layer::Layer;


pub struct NeuralNetwork<T: Float> {
    layers: Vec<Layer<T>>,
}

pub struct NetworkBuilder<T: Float> {
    layers: Vec<Layer<T>>,
    current_input_size: usize,
}

impl<T: Float + FromPrimitive + Debug> NeuralNetwork<T> {
    pub fn input(input_neurons: usize) -> NetworkBuilder<T> {
        NetworkBuilder {
            layers: Vec::new(),
            current_input_size: input_neurons,
        }
    }

    pub fn predict(&self, input: &Matrix<T>) -> Matrix<T> {
        let mut a = input.clone();
        for layer in &self.layers {
            a = layer.forward(&a);
        }
        a
    }

    fn forward_full(&self, input: &Matrix<T>) -> (Vec<Matrix<T>>, Vec<Matrix<T>>) {
        let mut activations = vec![input.clone()];
        let mut zs = Vec::new();

        let mut a = input.clone();
        for layer in &self.layers {
            let z = &(&layer.weights * &a) + &layer.bias;
            let mut a_next = z.clone();
            a_next.data.iter_mut().for_each(|v| *v = layer.activation.apply(*v));

            zs.push(z);
            activations.push(a_next.clone());
            a = a_next;
        }

        (activations, zs)
    }

    pub fn train(
        &mut self,
        input: &Matrix<T>,
        target: &Matrix<T>,
        lr: T,
    ) -> (T, bool) {
        let (activations, zs) = self.forward_full(input);
        let len = self.layers.len();

        let output = &activations[len];
        let loss = output.mse(target);

        let predicted_digit = output.argmax().0;
        let actual_digit = target.argmax().0;
        let is_correct = predicted_digit == actual_digit;

        let last_idx = len - 1;
        let mut delta = output.sub(target).component_mul(
            &zs[last_idx].map(|v| self.layers[last_idx].activation.derivative(v))
        );

        for i in (0..len).rev() {
            let input_t = activations[i].transpose();

            let dw = &delta * &input_t;
            let db = delta.clone();

            let next_delta = if i > 0 {
                let w_t = self.layers[i].weights.transpose();
                let z_prev = &zs[i - 1];
                let deriv = z_prev.map(|v| self.layers[i - 1].activation.derivative(v));
                Some((&w_t * &delta).component_mul(&deriv))
            } else {
                None
            };

            let layer = &mut self.layers[i];
            layer.weights = layer.weights.sub(&dw.mul_scalar(lr));
            layer.bias = layer.bias.sub(&db.mul_scalar(lr));

            if let Some(d) = next_delta {
                delta = d;
            }
        }

        (loss, is_correct)
    }
}

impl<T: Float + Debug + FromPrimitive> NetworkBuilder<T> {
    pub fn dense(mut self, neurons: usize, activation: Activation) -> Self {
        let layer = Layer::new(self.current_input_size, neurons, activation);
        self.layers.push(layer);
        self.current_input_size = neurons;

        self
    }

    pub fn build(self) -> NeuralNetwork<T> {
        NeuralNetwork {
            layers: self.layers,
        }
    }
}