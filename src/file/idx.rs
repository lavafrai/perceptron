use std::fs::File;
use std::io::Read;
use anyhow::Error;
use crate::math::matrix::Matrix;

pub fn read_idx3_file(path: &str) -> anyhow::Result<Vec<Matrix<u8>>> {
    let mut file = File::open(path)?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;

    if buffer.len() < 16 {
        return Err(Error::msg("File too small to be a valid IDX3 file"));
    }

    let magic_number = u32::from_be_bytes([buffer[0], buffer[1], buffer[2], buffer[3]]);
    if magic_number != 0x00000803 {
        return Err(Error::msg("Invalid magic number for IDX3 file"));
    }

    let num_images = u32::from_be_bytes([buffer[4], buffer[5], buffer[6], buffer[7]]) as usize;
    let num_rows = u32::from_be_bytes([buffer[8], buffer[9], buffer[10], buffer[11]]) as usize;
    let num_cols = u32::from_be_bytes([buffer[12], buffer[13], buffer[14], buffer[15]]) as usize;

    let expected_size = 16 + num_images * num_rows * num_cols;
    if buffer.len() != expected_size {
        return Err(Error::msg("File size does not match expected size based on header information"));
    }

    let mut images = Vec::with_capacity(num_images);
    for i in 0..num_images {
        let start = 16 + i * num_rows * num_cols;
        let end = start + num_rows * num_cols;
        let image_data = &buffer[start..end];
        let image_matrix = Matrix::from_vec(num_rows, num_cols, image_data.to_vec());
        images.push(image_matrix);
    }

    Ok(images)
}

pub fn read_idx1_file(path: &str) -> anyhow::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer)?;

    if buffer.len() < 8 {
        return Err(Error::msg("File too small to be a valid IDX1 file"));
    }

    let magic_number = u32::from_be_bytes([buffer[0], buffer[1], buffer[2], buffer[3]]);
    if magic_number != 0x00000801 {
        return Err(Error::msg("Invalid magic number for IDX1 file"));
    }

    let num_labels = u32::from_be_bytes([buffer[4], buffer[5], buffer[6], buffer[7]]) as usize;

    let expected_size = 8 + num_labels;
    if buffer.len() != expected_size {
        return Err(Error::msg("File size does not match expected size based on header information"));
    }

    let labels = buffer[8..].to_vec();
    Ok(labels)
}