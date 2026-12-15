//! # dsml-vision
//!
//! * [`image`] — `Image` (H×W×C, f32 in `[0, 1]`), PPM/PGM (P2/P3/P5/P6) codecs, resize, crop, flip, rotate, grayscale, normalise
//! * [`filter`] — 2-D convolution, Gaussian blur, Sobel gradients/edges, Otsu threshold, histogram equalisation
//! * [`features`] — HOG descriptors, Harris corners
//! * [`detect`] — bounding boxes, IoU, non-maximum suppression, connected-component labelling
//! * [`augment`] — random flips, crops, brightness/contrast jitter, Gaussian noise, cutout
//! * [`cnn`] — small convolutional image classifier built on `dsml-deep`
//! * [`yolo`] — single-shot grid object detector (YOLO-style head), mAP evaluation
//! * [`unet`] — U-Net semantic segmentation, mean IoU
//! * [`png`], [`jpeg`] — PNG and baseline JPEG codecs

pub mod augment;
pub mod cnn;
pub mod detect;
pub mod detr;
pub mod features;
pub mod filter;
pub mod image;
pub mod instance;
pub mod jpeg;
pub mod png;
pub mod unet;
pub mod yolo;

pub use image::Image;
pub use jpeg::{decode_jpeg, encode_jpeg};
pub use png::{decode_png, encode_png};
