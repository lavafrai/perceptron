use minifb::{Window, WindowOptions};
use crate::math::matrix::Matrix;

pub fn show_matrix_minifb(matrix: &Matrix<u8>, title: &str) {
    let scale = 10;
    let rows = matrix.rows;
    let cols = matrix.cols;

    let width = cols * scale;
    let height = rows * scale;

    let mut window = Window::new(
        title,
        width,
        height,
        WindowOptions {
            resize: true,
            scale: minifb::Scale::X1,
            ..WindowOptions::default()
        },
    ).unwrap();

    let mut buffer = vec![0u32; width * height];

    loop {
        for y in 0..rows {
            for x in 0..cols {
                let v = matrix.data[y * cols + x] as u32;
                let color = (v << 16) | (v << 8) | v;

                for dy in 0..scale {
                    for dx in 0..scale {
                        let px = x * scale + dx;
                        let py = y * scale + dy;
                        buffer[py * width + px] = color;
                    }
                }
            }
        }

        window.update_with_buffer(&buffer, width, height).unwrap();

        if !window.is_open() {
            break;
        }
    }
}

pub fn show_matrix_f32_minifb(matrix: &Matrix<f32>, title: &str) {
    let mut scaled_matrix = matrix.map(|v| {
        let v = (v * 255.0).clamp(0.0, 255.0);
        v as u8
    });
    if matrix.cols == 1 {
        scaled_matrix = Matrix::from_vec(28, 28, scaled_matrix.data);
    }
    show_matrix_minifb(&scaled_matrix, title);
}