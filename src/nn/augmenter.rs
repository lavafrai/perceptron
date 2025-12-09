use num_traits::{Float, FromPrimitive, Zero};
use rand::Rng;
use crate::math::matrix::Matrix;

pub struct ImageAugmenter {
    width: usize,
    height: usize,
}

impl ImageAugmenter {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
        }
    }

    pub fn apply_shift<T>(&self, img: &Matrix<T>, dx: isize, dy: isize) -> Matrix<T>
    where
        T: Float + FromPrimitive + Copy + Zero,
    {
        Matrix::from_fn(img.rows, img.cols, |r, c| {
            let y = r / self.width;
            let x = r % self.width;

            let src_x = x as isize - dx;
            let src_y = y as isize - dy;

            if src_x >= 0 && src_x < self.width as isize && src_y >= 0 && src_y < self.height as isize {
                let src_idx = (src_y as usize) * self.width + (src_x as usize);
                img.get(src_idx, 0)
            } else {
                T::zero()
            }
        })
    }

    pub fn apply_scale<T>(&self, img: &Matrix<T>, factor: f32) -> Matrix<T>
    where
        T: Float + FromPrimitive + Copy + Zero,
    {
        let cx = self.width as f32 / 2.0;
        let cy = self.height as f32 / 2.0;

        Matrix::from_fn(img.rows, img.cols, |r, c| {
            let y = r / self.width;
            let x = r % self.width;

            let src_x = ((x as f32 - cx) / factor + cx).round() as isize;
            let src_y = ((y as f32 - cy) / factor + cy).round() as isize;

            if src_x >= 0 && src_x < self.width as isize && src_y >= 0 && src_y < self.height as isize {
                let src_idx = (src_y as usize) * self.width + (src_x as usize);
                img.get(src_idx, 0)
            } else {
                T::zero()
            }
        })
    }

    pub fn apply_rotation<T>(&self, img: &Matrix<T>, angle_deg: f32) -> Matrix<T>
    where
        T: Float + FromPrimitive + Copy + Zero,
    {
        let angle_rad = angle_deg.to_radians();
        let cos_theta = angle_rad.cos();
        let sin_theta = angle_rad.sin();
        let cx = self.width as f32 / 2.0;
        let cy = self.height as f32 / 2.0;

        Matrix::from_fn(img.rows, img.cols, |r, c| {
            let y = r / self.width;
            let x = r % self.width;

            let src_x = ((x as f32 - cx) * cos_theta + (y as f32 - cy) * sin_theta + cx).round() as isize;
            let src_y = (-(x as f32 - cx) * sin_theta + (y as f32 - cy) * cos_theta + cy).round() as isize;

            if src_x >= 0 && src_x < self.width as isize && src_y >= 0 && src_y < self.height as isize {
                let src_idx = (src_y as usize) * self.width + (src_x as usize);
                img.get(src_idx, 0)
            } else {
                T::zero()
            }
        })
    }

    pub fn apply_random_augmentation<T>(&self, img: &Matrix<T>) -> Matrix<T>
    where
        T: Float + FromPrimitive + Copy + Zero,
    {
        let mut rng = rand::rng();
        let shift_x_range = -5..5;
        let shift_y_range = -5..5;
        let scale_range = 0.5..1.5;
        let rotation_range = -15.0..15.0;
        
        let dx: i8 = rng.random_range(shift_x_range);
        let dy: i8 = rng.random_range(shift_y_range);
        let scale_factor = rng.random_range(scale_range);
        let rotation_angle = rng.random_range(rotation_range);
        
        let shifted_img = self.apply_shift(img, dx as isize, dy as isize);
        let scaled_img = self.apply_scale(&shifted_img, scale_factor);
        let rotated_img = self.apply_rotation(&scaled_img, rotation_angle);
        
        rotated_img
    }
}