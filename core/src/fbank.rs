//! Bancs de filtres « Kaldi » (80 bandes mel, 16 kHz, fenêtres de 25 ms tous les 10 ms), identiques à
//! `torchaudio.compliance.kaldi.fbank` avec les réglages d'entraînement de WeSpeaker :
//! dither 0, retrait de la composante continue, pré-accentuation 0,97, fenêtre de Hamming,
//! FFT de 512 points, puissance, bandes mel triangulaires de 20 Hz à 8 kHz, logarithme.
//! L'entrée est à l'échelle d'un entier 16 bits (comme Kaldi) : on multiplie par 32768.

use std::sync::Arc;

use realfft::{RealFftPlanner, RealToComplex};

pub const SR: usize = 16000;
pub const FRAME: usize = 400; // 25 ms
pub const SHIFT: usize = 160; // 10 ms
pub const NFFT: usize = 512;
pub const MELS: usize = 80;
const LOW_HZ: f32 = 20.0;
const PREEMPH: f32 = 0.97;

fn mel(f: f32) -> f32 {
    1127.0 * (1.0 + f / 700.0).ln()
}

pub struct Fbank {
    window: Vec<f32>,
    /// Pour chaque bande : premier bin FFT et poids.
    banks: Vec<(usize, Vec<f32>)>,
    fft: Arc<dyn RealToComplex<f32>>,
    buf: Vec<f32>,
    spec: Vec<realfft::num_complex::Complex<f32>>,
    scratch: Vec<realfft::num_complex::Complex<f32>>,
}

impl Default for Fbank {
    fn default() -> Self {
        Self::new()
    }
}

impl Fbank {
    pub fn new() -> Self {
        let window = (0..FRAME)
            .map(|n| 0.54 - 0.46 * (2.0 * std::f64::consts::PI * n as f64 / (FRAME - 1) as f64).cos())
            .map(|w| w as f32)
            .collect();
        let (lo, hi) = (mel(LOW_HZ), mel(SR as f32 / 2.0));
        let delta = (hi - lo) / (MELS + 1) as f32;
        let bin_hz = SR as f32 / NFFT as f32;
        let banks = (0..MELS)
            .map(|m| {
                let (left, center) = (lo + m as f32 * delta, lo + (m + 1) as f32 * delta);
                let right = center + delta;
                // torchaudio : NFFT/2 bins (le bin de Nyquist a un poids nul)
                let w: Vec<f32> = (0..NFFT / 2)
                    .map(|k| {
                        let mk = mel(k as f32 * bin_hz);
                        let up = (mk - left) / (center - left);
                        let down = (right - mk) / (right - center);
                        up.min(down).max(0.0)
                    })
                    .collect();
                let first = w.iter().position(|v| *v > 0.0).unwrap_or(0);
                let last = w.iter().rposition(|v| *v > 0.0).unwrap_or(0);
                (first, w[first..=last].to_vec())
            })
            .collect();
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(NFFT);
        let spec = fft.make_output_vec();
        let scratch = fft.make_scratch_vec();
        Self { window, banks, fft, buf: vec![0.0; NFFT], spec, scratch }
    }

    /// Nombre de trames pour `n` échantillons (Kaldi, `snip_edges`).
    pub fn frames(n: usize) -> usize {
        if n < FRAME { 0 } else { 1 + (n - FRAME) / SHIFT }
    }

    /// Calcule les log-énergies mel de `x` (16 kHz, échelle -1..1) dans `out` (trames × 80),
    /// puis retire la moyenne de chaque bande sur le segment (CMN, comme WeSpeaker).
    pub fn compute_cmn(&mut self, x: &[f32], out: &mut Vec<f32>) {
        let nf = Self::frames(x.len());
        out.clear();
        out.resize(nf * MELS, 0.0);
        let mut power = [0.0f32; NFFT / 2 + 1];
        for f in 0..nf {
            let frame = &x[f * SHIFT..f * SHIFT + FRAME];
            let mean = frame.iter().sum::<f32>() / FRAME as f32 * 32768.0;
            let mut prev = 0.0f32;
            for (i, (&s, &w)) in frame.iter().zip(&self.window).enumerate() {
                let v = s * 32768.0 - mean;
                // pré-accentuation ; la première valeur est accentuée par elle-même (Kaldi)
                let pre = if i == 0 { v - PREEMPH * v } else { v - PREEMPH * prev };
                prev = v;
                self.buf[i] = pre * w;
            }
            self.buf[FRAME..].fill(0.0);
            self.fft.process_with_scratch(&mut self.buf, &mut self.spec, &mut self.scratch).unwrap();
            for (p, c) in power.iter_mut().zip(&self.spec) {
                *p = c.norm_sqr();
            }
            let row = &mut out[f * MELS..(f + 1) * MELS];
            for (o, (first, w)) in row.iter_mut().zip(&self.banks) {
                let e: f32 = w.iter().zip(&power[*first..]).map(|(a, b)| a * b).sum();
                *o = e.max(f32::EPSILON).ln();
            }
        }
        if nf > 0 {
            for m in 0..MELS {
                let mean = (0..nf).map(|f| out[f * MELS + m]).sum::<f32>() / nf as f32;
                for f in 0..nf {
                    out[f * MELS + m] -= mean;
                }
            }
        }
    }
}
