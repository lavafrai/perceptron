use num_traits::Float;

pub enum Activation {
    Sigmoid,
    Relu,
    Tanh,
    Linear,
}

impl Activation {
    pub fn apply<T: Float>(&self, x: T) -> T {
        match self {
            Activation::Sigmoid => {
                let one = T::one();
                one / (one + (-x).exp())
            },
            Activation::Relu => {
                if x > T::zero() { x } else { T::zero() }
            },
            Activation::Tanh => x.tanh(),
            Activation::Linear => x,
        }
    }

    pub fn derivative<T: Float>(&self, x: T) -> T {
        let one = T::one();
        let zero = T::zero();

        match self {
            Activation::Sigmoid => {
                let s = self.apply(x);
                s * (one - s)
            },
            Activation::Relu => {
                if x > zero { one } else { zero }
            },
            Activation::Tanh => {
                let t = x.tanh();
                one - (t * t)
            },
            Activation::Linear => one,
        }
    }
}