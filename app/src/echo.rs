//! Suppression de l'écho des enceintes, en trois étages (48 kHz, trames de 10 ms) :
//!   1. AEC3 de WebRTC (sonora) en soustraction seule : retire l'écho prévisible ;
//!   2. réseau anti-écho résiduel (tools/train_res) : retire la réverbération de la pièce et la
//!      distorsion des enceintes, en regardant ce qui est parti vers les enceintes ;
//!   3. aigus > 10 kHz repris du micro : l'AEC3 les ternit et l'écho y est négligeable.
//! Latence : 562 (AEC3) + 480 (réseau) + 127 (filtres) échantillons, soit 24 ms.
use std::collections::VecDeque;
use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use sonora::config::EchoCanceller;
use sonora::{AudioProcessing, Config, StreamConfig};
use tract_onnx::prelude::*;

pub const HOP: usize = 480;
const NFFT: usize = 960;
const BINS: usize = NFFT / 2 + 1;
const NB: usize = 64;
const HID: usize = 256;
/// Cases données en détail au réseau (0..8 kHz).
const FB: usize = 161;
const NIN: usize = 2 * NB + 2 * FB;
/// Lissage des gains : ±2 cases en fréquence, puis mémoire de 85 % de la trame précédente
/// (réglage « F » choisi à l'écoute, avec un plancher de -10 dB).
const SMOOTH: usize = 2;
const RELEASE: f32 = 0.85;
/// Retard de la sortie de l'AEC3 sur le micro (bancs de filtres), en échantillons.
pub const AEC_LAT: usize = 562;
const XO_TAPS: usize = 255;

/// Préréglages de l'étage de suppression de l'AEC3 (1 = WebRTC d'origine ; plus grand = plus doux).
pub fn aec_config(softness: f32) -> sonora::config::EchoCanceller3Config {
    let mut ec = sonora::config::EchoCanceller3Config::default();
    let k = softness;
    if k > 1.0 {
        for t in [&mut ec.suppressor.normal_tuning, &mut ec.suppressor.nearend_tuning] {
            for m in [&mut t.mask_lf, &mut t.mask_hf] {
                m.enr_transparent *= k;
                m.enr_suppress *= k;
                m.emr_transparent *= k;
            }
        }
        ec.ep_strength.default_gain = 1.0 / k.sqrt();
        let d = &mut ec.suppressor.dominant_nearend_detection;
        d.snr_threshold = 30.0 / k;
        d.trigger_threshold = (12.0 / k.sqrt()) as i32;
        d.hold_duration = 100;
    }
    ec
}

pub fn new_aec(softness: f32, initial_delay_ms: u32) -> AudioProcessing {
    let mut cfg = aec_config(softness);
    if initial_delay_ms > 0 {
        cfg.delay.default_delay = (initial_delay_ms / 4) as usize; // blocs de 4 ms
    }
    AudioProcessing::builder()
        .config(Config { echo_canceller: Some(EchoCanceller::default()), ..Default::default() })
        .capture_config(StreamConfig::new(48000, 1))
        .render_config(StreamConfig::new(48000, 1))
        .echo_canceller3_config(cfg)
        .build()
}

type Plan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

/// Réseau anti-écho résiduel, trame par trame (STFT 20 ms, pas 10 ms, fenêtre racine de Hann).
pub struct Residual {
    plan: Plan,
    w: Vec<f32>, // NB x BINS
    win: Vec<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
    e_hist: Vec<f32>,
    x_hist: Vec<f32>,
    ola: Vec<f32>,
    h1: Tensor,
    h2: Tensor,
    spec_e: Vec<Complex32>,
    spec_x: Vec<Complex32>,
    scratch: Vec<f32>,
    prev_g: Vec<f32>,
    pub strength: f32,
    /// Gain minimal par case (1 = rien retiré) : limite la profondeur des variations.
    pub floor: f32,
    /// Mémoire de la trame précédente (0..1) : plus grand = gains plus lents.
    pub release: f32,
    pub last_gain: f32,
}

impl Residual {
    pub fn new(onnx: &[u8], bands: &[u8]) -> TractResult<Self> {
        let model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(onnx))?
            .with_input_fact(0, f32::fact([1, 1, NIN]).into())?
            .with_input_fact(1, f32::fact([1, 1, HID]).into())?
            .with_input_fact(2, f32::fact([1, 1, HID]).into())?;
        let plan = model.into_optimized()?.into_runnable()?;
        let w: Vec<f32> = bands.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(w.len(), NB * BINS, "res_bands.bin");
        let win = (0..NFFT).map(|i| (0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / NFFT as f32).cos()).sqrt()).collect();
        let mut pl = RealFftPlanner::<f32>::new();
        let zeros = || Tensor::zero::<f32>(&[1, 1, HID]).unwrap();
        Ok(Self {
            plan,
            w,
            win,
            fwd: pl.plan_fft_forward(NFFT),
            inv: pl.plan_fft_inverse(NFFT),
            e_hist: vec![0.0; NFFT],
            x_hist: vec![0.0; NFFT],
            ola: vec![0.0; NFFT],
            h1: zeros(),
            h2: zeros(),
            spec_e: vec![Complex32::default(); BINS],
            spec_x: vec![Complex32::default(); BINS],
            scratch: vec![0.0; NFFT],
            prev_g: vec![1.0; BINS],
            strength: 0.5,
            floor: 0.3,
            release: RELEASE,
            last_gain: 1.0,
        })
    }

    fn stft(&mut self, which: u8) {
        let (hist, spec) = if which == 0 { (&self.e_hist, &mut self.spec_e) } else { (&self.x_hist, &mut self.spec_x) };
        for (s, (h, w)) in self.scratch.iter_mut().zip(hist.iter().zip(&self.win)) {
            *s = h * w;
        }
        self.fwd.process(&mut self.scratch, spec).unwrap();
    }

    /// `e` : 10 ms de sortie AEC3 ; `x` : 10 ms de ce qui est parti vers les enceintes, recalé.
    /// Écrit 10 ms nettoyées dans `out` (avec 10 ms de retard).
    pub fn process(&mut self, e: &[f32], x: &[f32], out: &mut [f32]) -> TractResult<()> {
        self.e_hist.copy_within(HOP.., 0);
        self.e_hist[HOP..].copy_from_slice(e);
        self.x_hist.copy_within(HOP.., 0);
        self.x_hist[HOP..].copy_from_slice(x);
        self.stft(0);
        self.stft(1);
        let mut feats = vec![0.0f32; NIN];
        for b in 0..NB {
            let row = &self.w[b * BINS..(b + 1) * BINS];
            let (mut pe, mut px) = (0.0f32, 0.0f32);
            for k in 0..BINS {
                pe += row[k] * self.spec_e[k].norm_sqr();
                px += row[k] * self.spec_x[k].norm_sqr();
            }
            feats[b] = (pe + 1e-10).log10() / 4.0 + 2.0;
            feats[NB + b] = (px + 1e-10).log10() / 4.0 + 2.0;
        }
        for k in 0..FB {
            feats[2 * NB + k] = (self.spec_e[k].norm_sqr() + 1e-10).log10() / 4.0 + 2.0;
            feats[2 * NB + FB + k] = (self.spec_x[k].norm_sqr() + 1e-10).log10() / 4.0 + 2.0;
        }
        let f = tract_ndarray::Array3::from_shape_vec((1, 1, NIN), feats)?.into_tensor();
        let res = self.plan.run(tvec!(f.into(), self.h1.clone().into(), self.h2.clone().into()))?;
        let g = res[0].to_array_view::<f32>()?;
        let g: Vec<f32> = g.iter().map(|v| v.powf(self.strength)).collect();
        self.h1 = res[1].clone().into_tensor();
        self.h2 = res[2].clone().into_tensor();
        // lissage en fréquence (moyenne sur 5 cases, bords répétés) puis dans le temps
        for k in 0..BINS {
            let mut s = 0.0;
            for j in 0..=2 * SMOOTH {
                s += g[(k + j).saturating_sub(SMOOTH).min(BINS - 1)];
            }
            let gk = self.release * self.prev_g[k] + (1.0 - self.release) * (s / (2 * SMOOTH + 1) as f32).max(self.floor);
            self.prev_g[k] = gk;
            self.spec_e[k] *= gk;
        }
        self.last_gain = self.prev_g.iter().sum::<f32>() / BINS as f32;
        self.spec_e[0].im = 0.0;
        self.spec_e[BINS - 1].im = 0.0;
        self.inv.process(&mut self.spec_e, &mut self.scratch).unwrap();
        let norm = 1.0 / NFFT as f32;
        for i in 0..NFFT {
            self.ola[i] += self.scratch[i] * self.win[i] * norm;
        }
        out.copy_from_slice(&self.ola[..HOP]);
        self.ola.copy_within(HOP.., 0);
        self.ola[HOP..].fill(0.0);
        Ok(())
    }
}

/// Filtres complémentaires à phase linéaire (coupure 10 kHz) : graves/médiums d'un signal + aigus d'un autre.
pub struct HighsFromMic {
    lp: Vec<f32>,
    a: VecDeque<f32>,
    b: VecDeque<f32>,
}

impl HighsFromMic {
    pub fn new() -> Self {
        let n = XO_TAPS;
        let fc = 10_000.0 / 48_000.0;
        let pi = std::f32::consts::PI;
        let lp = (0..n)
            .map(|i| {
                let k = i as f32 - (n / 2) as f32;
                let s = if k == 0.0 { 2.0 * fc } else { (2.0 * pi * fc * k).sin() / (pi * k) };
                s * (0.42 - 0.5 * (2.0 * pi * i as f32 / (n - 1) as f32).cos() + 0.08 * (4.0 * pi * i as f32 / (n - 1) as f32).cos())
            })
            .collect();
        Self { lp, a: VecDeque::from(vec![0.0; n]), b: VecDeque::from(vec![0.0; n]) }
    }

    /// `low` : signal traité ; `high` : micro, aligné sur `low`. Retard : 127 échantillons.
    pub fn process(&mut self, low: &[f32], high: &[f32], out: &mut [f32]) {
        let n = XO_TAPS;
        for i in 0..low.len() {
            self.a.pop_front();
            self.a.push_back(low[i]);
            self.b.pop_front();
            self.b.push_back(high[i]);
            let (mut la, mut lb) = (0.0, 0.0);
            for (k, h) in self.lp.iter().enumerate() {
                la += h * self.a[n - 1 - k];
                lb += h * self.b[n - 1 - k];
            }
            out[i] = la + self.b[n - 1 - n / 2] - lb;
        }
    }
}

/// Les trois étages réunis, trame de 10 ms par trame de 10 ms.
pub struct EchoKiller {
    pub aec: AudioProcessing,
    pub residual: Option<Residual>,
    /// Faux : réseau sauté (mais même retard, pour ne pas décaler le son).
    pub residual_enabled: bool,
    xo: HighsFromMic,
    ref_hist: VecDeque<f32>, // ce qui est parti vers les enceintes, ~1,5 s
    mic_hist: VecDeque<f32>, // micro, pour les aigus
    buf: Vec<f32>,
    buf2: Vec<f32>,
    prev: Vec<f32>,
    pub delay_ms: i32,
}

impl EchoKiller {
    /// `initial_delay_ms` : dernier retard d'écho mesuré (0 si inconnu), pour démarrer au bon endroit.
    pub fn new(softness: f32, residual: Option<Residual>, initial_delay_ms: u32) -> Self {
        Self {
            aec: new_aec(softness, initial_delay_ms),
            residual,
            residual_enabled: true,
            xo: HighsFromMic::new(),
            ref_hist: VecDeque::from(vec![0.0; 72_000]),
            mic_hist: VecDeque::from(vec![0.0; AEC_LAT + 2 * HOP]),
            buf: vec![0.0; HOP],
            buf2: vec![0.0; HOP],
            prev: vec![0.0; HOP],
            delay_ms: initial_delay_ms as i32,
        }
    }

    /// Latence totale (échantillons).
    pub fn latency(&self) -> usize {
        AEC_LAT + if self.residual.is_some() { HOP } else { 0 } + XO_TAPS / 2
    }

    /// `mic` et `spk` : 10 ms (480 échantillons) ; `out` : 10 ms sans écho.
    pub fn process(&mut self, mic: &[f32], spk: &[f32], out: &mut [f32]) {
        let mut r = [0.0f32; HOP];
        self.aec.process_render_f32(&[spk], &mut [&mut r]).unwrap();
        self.aec.process_capture_f32(&[mic], &mut [&mut self.buf]).unwrap();
        self.ref_hist.drain(..HOP);
        self.ref_hist.extend(spk);
        self.mic_hist.drain(..HOP);
        self.mic_hist.extend(mic);
        if let Some(d) = self.aec.statistics().delay_ms {
            self.delay_ms = d;
        }
        let on = self.residual_enabled;
        let mic_lag = if let Some(res) = self.residual.as_mut().filter(|_| on) {
            // référence recalée sur la sortie AEC3 : retard estimé + latence de l'AEC3
            let lag = (self.delay_ms.max(0) as usize * 48 + AEC_LAT).min(self.ref_hist.len() - HOP);
            let start = self.ref_hist.len() - HOP - lag;
            let x: Vec<f32> = self.ref_hist.range(start..start + HOP).copied().collect();
            res.process(&self.buf, &x, &mut self.buf2).unwrap();
            AEC_LAT + HOP
        } else if self.residual.is_some() {
            // même retard d'une trame que le réseau
            std::mem::swap(&mut self.buf2, &mut self.prev);
            self.prev.copy_from_slice(&self.buf);
            AEC_LAT + HOP
        } else {
            self.buf2.copy_from_slice(&self.buf);
            AEC_LAT
        };
        let start = self.mic_hist.len() - HOP - mic_lag;
        let m: Vec<f32> = self.mic_hist.range(start..start + HOP).copied().collect();
        self.xo.process(&self.buf2, &m, out);
    }
}
