//! Micro virtuel : ta voix seule, sans l'écho des enceintes ni les autres voix.
pub mod echo;
pub mod engine;
pub mod i18n;
pub mod profile;
pub mod settings;
pub mod trainer;

pub const RES_ONNX: &[u8] = include_bytes!("../models/res.onnx");
pub const RES_BANDS: &[u8] = include_bytes!("../models/res_bands.bin");
