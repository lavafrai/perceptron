use std::fmt::{Debug, Formatter};
use std::ops;
use num_traits::{Float, FromPrimitive, Num, Zero};

#[derive(Clone)]
pub struct Matrix<T> {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) data: Vec<T>,
}

impl<T> Matrix<T>
where
    T: Num + Copy,
{
    pub fn new(rows: usize, cols: usize, initial: T) -> Matrix<T> {
        Matrix {
            rows,
            cols,
            data: vec![initial; rows * cols],
        }
    }
    
    pub fn from_vec(rows: usize, cols: usize, data: Vec<T>) -> Matrix<T> {
        assert!(rows > 0 && cols > 0);
        assert_eq!(rows * cols, data.len());
        Matrix { rows, cols, data }
    }

    pub fn from_fn<F>(rows: usize, cols: usize, mut f: F) -> Matrix<T>
    where
        F: FnMut(usize, usize) -> T,
    {
        assert!(rows > 0 && cols > 0);
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Matrix { rows, cols, data }
    }

    #[inline]
    fn index(&self, row: usize, col: usize) -> usize {
        assert!(row < self.rows && col < self.cols);
        row * self.cols + col
    }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> T {
        let idx = self.index(row, col);
        self.data[idx]
    }

    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: T) {
        let idx = self.index(row, col);
        self.data[idx] = value;
    }

    pub fn transpose(&self) -> Matrix<T> {
        let mut result = Matrix::new(self.cols, self.rows, T::zero());
        for r in 0..self.rows {
            for c in 0..self.cols {
                result.set(c, r, self.get(r, c));
            }
        }
        result
    }

    pub fn map<F, R>(&self, func: F) -> Matrix<R>
    where
        F: Fn(T) -> R,
        R: Num + Copy,
    {
        let mut result = Matrix::new(self.rows, self.cols, R::zero());
        for i in 0..self.data.len() {
            result.data[i] = func(self.data[i]);
        }
        result
    }

    pub fn component_mul(&self, other: &Matrix<T>) -> Matrix<T> {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let mut result = Matrix::new(self.rows, self.cols, T::zero());
        for i in 0..self.data.len() {
            result.data[i] = self.data[i] * other.data[i];
        }
        result
    }

    pub fn sub(&self, other: &Matrix<T>) -> Matrix<T> {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let mut result = Matrix::new(self.rows, self.cols, T::zero());
        for i in 0..self.data.len() {
            result.data[i] = self.data[i] - other.data[i];
        }
        result
    }

    pub fn mul_scalar(&self, scalar: T) -> Matrix<T> {
        let mut result = Matrix::new(self.rows, self.cols, T::zero());
        for i in 0..self.data.len() {
            result.data[i] = self.data[i] * scalar;
        }
        result
    }

    pub fn flatten(&self) -> Matrix<T> {
        Matrix::from_vec(self.rows * self.cols, 1, self.data.clone())
    }

    pub fn flatter_row(&self) -> Matrix<T> {
        Matrix::from_vec(1, self.rows * self.cols, self.data.clone())
    }

    pub fn fill(&mut self, value: T) {
        for i in 0..self.data.len() {
            self.data[i] = value;
        }
    }
}

impl<T> Matrix<T>
where
    T: Float + FromPrimitive,
{
    pub fn mse(&self, target: &Matrix<T>) -> T {
        assert_eq!(self.rows, target.rows);
        assert_eq!(self.cols, target.cols);

        let mut sum_squared_error = T::zero();
        for i in 0..self.data.len() {
            let diff = self.data[i] - target.data[i];
            sum_squared_error = sum_squared_error + (diff * diff);
        }

        let count = T::from_usize(self.data.len()).expect("Unable to convert usize to T");

        sum_squared_error / count
    }

    pub fn argmax(&self) -> (usize, usize) {
        if self.data.is_empty() {
            return (0, 0);
        }

        let mut max_val = self.get(0, 0);
        let mut max_idx = (0, 0);

        for r in 0..self.rows {
            for c in 0..self.cols {
                let val = self.get(r, c);

                if val > max_val {
                    max_val = val;
                    max_idx = (r, c);
                }
            }
        }
        max_idx
    }
}

impl<T> ops::Mul for &Matrix<T>
where
    T: Num + Copy
{
    type Output = Matrix<T>;

    fn mul(self, rhs: Self) -> Matrix<T> {
        assert_eq!(self.cols, rhs.rows);
        let mut result = Matrix::new(self.rows, rhs.cols, T::zero());
        for r in 0..self.rows {
            for c in 0..rhs.cols {
                let mut sum = T::zero();
                for k in 0..self.cols {
                    sum = sum + (self.get(r, k) * rhs.get(k, c));
                }
                result.set(r, c, sum);
            }
        }
        result
    }
}

impl<T> ops::Add for &Matrix<T>
where
    T: Num + Copy
{
    type Output = Matrix<T>;

    fn add(self, rhs: Self) -> Matrix<T> {
        assert_eq!(self.rows, rhs.rows);
        assert_eq!(self.cols, rhs.cols);
        let mut result = Matrix::new(self.rows, self.cols, T::zero());
        for r in 0..self.rows {
            for c in 0..self.cols {
                let sum = self.get(r, c) + rhs.get(r, c);
                result.set(r, c, sum);
            }
        }
        result
    }
}

impl<T: Debug + Copy + Num> Debug for Matrix<T> {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(f, "Matrix {}x{}\n", self.rows, self.cols)?;
        for r in 0..self.rows {
            let row_data: Vec<T> = (0..self.cols).map(|c| self.get(r, c)).collect();
            writeln!(f, "{:?}", row_data)?;
        }
        Ok(())
    }
}
