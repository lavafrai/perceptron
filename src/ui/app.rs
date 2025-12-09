use std::sync::{mpsc, Arc};
use std::sync::mpsc::{Receiver, Sender};
use std::thread;
use eframe::egui;
use eframe::egui::{Color32, StrokeKind};
use crate::math::matrix::Matrix;
use crate::nn::nn::NeuralNetwork;
use crate::nn::output_config::OutputConfig;

pub struct UiApp {
    pub nn: Arc<NeuralNetwork<f32>>,
    pub output_config: OutputConfig,
    pub grid: Matrix<u8>,
    pub prediction: Option<Vec<f32>>,

    task_sender: Sender<Vec<f32>>,
    result_receiver: Receiver<Vec<f32>>,
}

impl UiApp {
    pub fn new(nn: NeuralNetwork<f32>, output_config: OutputConfig) -> Self {
        let (tx_task, rx_task): (Sender<Vec<f32>>, Receiver<Vec<f32>>) = mpsc::channel();
        let (tx_result, rx_result) = mpsc::channel();

        let app = Self {
            nn: Arc::new(nn),
            output_config: output_config.clone(),
            grid: Matrix::new(28, 28, 0),
            prediction: None,
            task_sender: tx_task,
            result_receiver: rx_result,
        };

        {
            let nn = app.nn.clone();
            let num_classes = output_config.num_classes();
            thread::spawn(move || {
                while let Ok(pixels) = rx_task.recv() {
                    let input = Matrix::from_vec(28 * 28, 1, pixels);
                    let output = nn.predict(&input);
                    let mut pred = vec![0.0; num_classes];
                    for i in 0..num_classes {
                        pred[i] = output.get(i, 0);
                    }
                    tx_result.send(pred).unwrap();
                }
            });
        }

        app
    }

    fn clear(&mut self) {
        self.grid.fill(0);
        self.prediction = None;
    }

    fn predict(&mut self) {
        let input = self.grid.flatten().map(|x| { (x as f32) / 255.0 });

        let output = self.nn.predict(&input);
        let mut pred = vec![0.0; self.output_config.num_classes()];
        for i in 0..self.output_config.num_classes() {
            pred[i] = output.get(i, 0);
        }

        self.prediction = Some(pred);
        println!("Prediction: {:?}", self.prediction);
    }

    fn paint_at(&mut self, x: isize, y: isize, intensity: f32) {
        if x >= 0 && x < 28 && y >= 0 && y < 28 {
            let current = self.grid.get(y as usize, x as usize) as f32;
            let added = (intensity * 255.0).min(255.0 - current);
            self.grid.set(y as usize, x as usize, (current + added) as u8);
        }
    }

    fn erase_at(&mut self, x: isize, y: isize, intensity: f32) {
        if x >= 0 && x < 28 && y >= 0 && y < 28 {
            let current = self.grid.get(y as usize, x as usize) as f32;
            let removed = (intensity * 255.0).min(current);
            self.grid.set(y as usize, x as usize, (current - removed) as u8);
        }
    }

    fn ui(&mut self, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ctx, |ui| {
            if let Ok(pred) = self.result_receiver.try_recv() {
                self.prediction = Some(pred);
            };

            self.ui_top_bar(ui);
            ui.add_space(10.0);

            ui.horizontal(|ui| {
                self.ui_canvas(ui);
                self.ui_predictions(ui);
            })
        });
    }

    fn ui_top_bar(&mut self, ui: &mut egui::Ui) {
        let heading = format!("Draw a symbol ({} classes)", self.output_config.num_classes());
        ui.heading(heading);
        ui.horizontal(|ui| {
            if ui.button("Clear").clicked() {
                self.clear();
            }
            if ui.button("Predict").clicked() {
                self.predict();
            }
        });
    }

    fn ui_canvas(&mut self, ui: &mut egui::Ui) {
        let canvas_size = 280.0;
        let pixel_size = canvas_size / 28.0;

        let (response, painter) = ui.allocate_painter(
            egui::Vec2::new(canvas_size, canvas_size),
            egui::Sense::click_and_drag(),
        );
        let rect = response.rect;
        painter.rect_stroke(
            rect,
            0.0,
            egui::Stroke::new(1.0, egui::Color32::GRAY),
            StrokeKind::Outside,
        );

        self.ui_canvas_input(&response, rect, pixel_size);
        self.ui_canvas_grid(&painter, rect, pixel_size);
    }

    fn ui_canvas_input(&mut self, response: &egui::Response, rect: egui::Rect, pixel_size: f32) {
        let is_left_click = response.dragged_by(egui::PointerButton::Primary) || response.clicked_by(egui::PointerButton::Primary);
        let is_right_click = response.dragged_by(egui::PointerButton::Secondary) || response.clicked_by(egui::PointerButton::Secondary);

        if is_left_click || is_right_click {
            if let Some(pos) = response.interact_pointer_pos() {
                let local_pos = pos - rect.min;
                let x = (local_pos.x / pixel_size).floor() as isize;
                let y = (local_pos.y / pixel_size).floor() as isize;

                if is_left_click {
                    self.paint_at(x, y, 1.0);
                    self.paint_at(x + 1, y, 0.5);
                    self.paint_at(x - 1, y, 0.5);
                    self.paint_at(x, y + 1, 0.5);
                    self.paint_at(x, y - 1, 0.5);
                } else if is_right_click {
                    self.erase_at(x, y, 1.0);
                    self.erase_at(x + 1, y, 0.5);
                    self.erase_at(x - 1, y, 0.5);
                    self.erase_at(x, y + 1, 0.5);
                    self.erase_at(x, y - 1, 0.5);
                }

                self.schedule_prediction();
            }
        }
    }

    fn ui_canvas_grid(&self, painter: &egui::Painter, rect: egui::Rect, pixel_size: f32) {
        for row in 0..28 {
            for col in 0..28 {
                let brightness = self.grid.get(row, col);
                let color = egui::Color32::from_gray(brightness);
                let px_rect = egui::Rect::from_min_size(
                    rect.min + egui::vec2(col as f32 * pixel_size, row as f32 * pixel_size),
                    egui::vec2(pixel_size, pixel_size),
                );
                painter.rect_filled(px_rect, 0.0, color);
            }
        }
    }

    fn ui_predictions(&self, ui: &mut egui::Ui) {
        ui.vertical(|ui| {
            ui.heading("Predictions:");
            if let Some(ref pred) = self.prediction {
                let max_index = pred
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i);

                for (i, &prob) in pred.iter().enumerate() {
                    ui.horizontal(|ui| {
                        let label_text = self.output_config.label(i);
                        let label = if Some(i) == max_index {
                            egui::RichText::new(format!("{}: ", label_text)).color(Color32::DARK_GREEN)
                        } else {
                            egui::RichText::new(format!("{}: ", label_text))
                        };

                        let mut bar = egui::ProgressBar::new(prob).show_percentage();
                        if Some(i) == max_index {
                            bar = bar.fill(egui::Color32::DARK_GREEN);
                        }

                        ui.label(label);
                        ui.add_space(10.0);
                        ui.add(bar);
                    });
                }
            }
        });
    }

    fn schedule_prediction(&mut self) {
        let pixels: Vec<f32> = self.grid.data.iter().map(|&x| (x as f32) / 255.0).collect();
        self.task_sender.send(pixels).unwrap();
    }
}

impl eframe::App for UiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.ui(ctx);
    }
}
