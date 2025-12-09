use std::fmt::Debug;
use num_traits::{Float, FromPrimitive, Num, Zero};
use rand::Rng;
use crate::math::matrix::Matrix;
use crate::nn::activation::Activation;

pub struct Layer<T: Num> {
    pub weights: Matrix<T>,
    pub bias: Matrix<T>,
    pub activation: Activation,
}

impl<T> Layer<T>
where
    T: Float + FromPrimitive + Debug,
{
    pub fn new(in_neurons: usize, out_neurons: usize, activation: Activation) -> Self {
        let mut rng = rand::rng();

        let weights = Matrix::from_fn(out_neurons, in_neurons, |_, _| {
            let val: f64 = rng.random_range(-0.1..0.1);
            T::from_f64(val).unwrap()
        });

        let bias = Matrix::from_fn(out_neurons, 1, |_, _| T::zero());

        Self {
            weights,
            bias,
            activation,
        }
    }

    pub fn forward(&self, input: &Matrix<T>) -> Matrix<T> {
        let mut z = &self.weights * input;
        z = &z + &self.bias;
        z.data.iter_mut().for_each(|v| *v = self.activation.apply(*v));

        z
    }
}