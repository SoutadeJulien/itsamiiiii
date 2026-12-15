//! Silero VAD v5 (MIT, snakers4/silero-vad) exécuté par tract, le même moteur ONNX que DeepFilterNet.
//! Entrée : 512 échantillons à 16 kHz (32 ms) précédés des 64 derniers du bloc précédent (contexte),
//! plus l'état récurrent [2, 1, 128]. Sortie : probabilité qu'il y ait de la voix humaine.

use tract_onnx::prelude::*;

const MODEL: &[u8] = include_bytes!("../models/silero_vad_16k_op15.onnx");
pub const WINDOW: usize = 512;
const CONTEXT: usize = 64;

type Plan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

pub struct SileroVad {
    plan: Plan,
    state: Tensor,
    context: [f32; CONTEXT],
    sr: Tensor,
    has_sr: bool,
}

impl SileroVad {
    pub fn new() -> TractResult<Self> {
        let mut model = tract_onnx::onnx().model_for_read(&mut std::io::Cursor::new(MODEL))?;
        let names: Vec<String> = model.input_outlets()?.iter().map(|o| model.node(o.node).name.clone()).collect();
        let has_sr = names.iter().any(|n| n == "sr");
        for (i, name) in names.iter().enumerate() {
            match name.as_str() {
                "input" => model.set_input_fact(i, f32::fact([1, CONTEXT + WINDOW]).into())?,
                "state" => model.set_input_fact(i, f32::fact([2, 1, 128]).into())?,
                "sr" => model.set_input_fact(i, i64::fact([0usize; 0]).into())?,
                other => tract_onnx::prelude::tract_data::anyhow::bail!("entrée inattendue du VAD : {other}"),
            }
        }
        let plan = model.into_optimized()?.into_runnable()?;
        Ok(Self {
            plan,
            state: Tensor::zero::<f32>(&[2, 1, 128])?,
            context: [0.0; CONTEXT],
            sr: tensor0(16000i64),
            has_sr,
        })
    }

    /// Probabilité de voix (0..1) pour 512 nouveaux échantillons à 16 kHz.
    pub fn process(&mut self, window: &[f32]) -> TractResult<f32> {
        debug_assert_eq!(window.len(), WINDOW);
        let mut x = Vec::with_capacity(CONTEXT + WINDOW);
        x.extend_from_slice(&self.context);
        x.extend_from_slice(window);
        self.context.copy_from_slice(&window[WINDOW - CONTEXT..]);
        let input = tract_ndarray::Array2::from_shape_vec((1, CONTEXT + WINDOW), x)?.into_tensor();
        let mut inputs: TVec<TValue> = tvec!(input.into(), self.state.clone().into());
        if self.has_sr {
            inputs.push(self.sr.clone().into());
        }
        let mut out = self.plan.run(inputs)?;
        self.state = out.pop().unwrap().into_tensor();
        let prob = out.pop().unwrap();
        Ok(*prob.to_array_view::<f32>()?.iter().next().unwrap_or(&0.0))
    }

    pub fn reset(&mut self) {
        self.state = Tensor::zero::<f32>(&[2, 1, 128]).unwrap();
        self.context = [0.0; CONTEXT];
    }
}
