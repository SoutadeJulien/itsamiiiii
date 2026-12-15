//! Compensation du niveau de la voix après DeepFilterNet.
//!
//! Mesuré sur un vrai micro : quand le bruit est fort, DFN retire aussi un peu de voix (-3 à -5 dB).
//! On compare donc l'énergie de l'entrée et celle de la sortie de DFN, mais seulement sur les trames
//! où la voix est sûre (VAD > 0,9) et le bruit négligeable (SNR local estimé par DFN > 12 dB) :
//! là, l'entrée est presque de la voix pure, et l'écart est ce que DFN a pris à la voix.
//! L'écart se mesure dans trois bandes de la voix (300-1000, 1000-3000, 3000-8000 Hz), et le gain
//! retenu est la plus PETITE des trois pertes : aucune bande ne ressort plus fort que l'original.
//! Mesuré sur un micro : DFN y retirait 6-7 dB sous 3 kHz mais presque rien au-dessus. Un gain calé
//! sur l'énergie totale (+7 dB) faisait ressortir les aigus 5-7 dB au-dessus de l'original : voix dure,
//! crêtes plus fortes, écrasées par le compresseur de l'écoute (« compressé »).
//! Le gain qui en découle (0 à +12 dB) varie lentement (~0,5 s) : il remonte le niveau sans « pomper ».
//! Il ne peut pas ramener de bruit dans les pauses : il multiplie la sortie nettoyée, que VoiceGuard
//! coupe ensuite quand personne ne parle.

use std::collections::VecDeque;

const MAX_DB: f32 = 12.0;
const MIN_FRAMES: u32 = 30; // 300 ms de voix sûre avant de compenser
const SR: f32 = 48000.0;

/// Biquad (RBJ), forme directe II transposée.
#[derive(Clone, Copy)]
struct Biquad { b: [f32; 3], a: [f32; 2], z: [f32; 2] }

impl Biquad {
    fn new(highpass: bool, f0: f32) -> Self {
        let w = 2.0 * std::f32::consts::PI * f0 / SR;
        let (sn, cs) = w.sin_cos();
        let alpha = sn / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let b = if highpass { [(1.0 + cs) / 2.0, -(1.0 + cs), (1.0 + cs) / 2.0] } else { [(1.0 - cs) / 2.0, 1.0 - cs, (1.0 - cs) / 2.0] };
        Self { b: [b[0] / a0, b[1] / a0, b[2] / a0], a: [-2.0 * cs / a0, (1.0 - alpha) / a0], z: [0.0; 2] }
    }
    fn run(&mut self, x: f32) -> f32 {
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// Bande passante (24 dB/oct sous `lo`, les graves dominent souvent l'énergie ; 12 dB/oct au-dessus de `hi`).
#[derive(Clone, Copy)]
struct Band { hp: [Biquad; 2], lp: Biquad }

impl Band {
    fn new(lo: f32, hi: f32) -> Self { Self { hp: [Biquad::new(true, lo); 2], lp: Biquad::new(false, hi) } }
}

/// Bandes de la voix où se mesure la perte.
const BANDS: [(f32, f32); 3] = [(300.0, 1000.0), (1000.0, 3000.0), (3000.0, 8000.0)];
const NB: usize = BANDS.len();

#[derive(Clone, Copy)]
struct VoiceBands([Band; NB]);

impl VoiceBands {
    fn new() -> Self { Self(BANDS.map(|(lo, hi)| Band::new(lo, hi))) }
    /// Énergie moyenne d'une trame dans chaque bande.
    fn energy(&mut self, x: &[f32]) -> [f64; NB] {
        let mut e = [0.0f64; NB];
        for (b, eb) in self.0.iter_mut().zip(e.iter_mut()) {
            for &v in x {
                let a = b.hp[0].run(v);
                let c = b.hp[1].run(a);
                let y = b.lp.run(c) as f64;
                *eb += y * y;
            }
            *eb /= x.len().max(1) as f64;
        }
        e
    }
}

pub struct Makeup {
    pub enabled: bool,
    band_in: VoiceBands,
    band_out: VoiceBands,
    in_hist: VecDeque<[f64; NB]>, // énergie des trames d'entrée récentes (DFN sort avec du retard)
    delay: usize,
    acc_in: [f64; NB],
    acc_out: [f64; NB],
    n: u32,
    target_db: f32,
    gain_db: f32,
    acc_coef: f64,
    gain_coef: f32,
}

impl Makeup {
    /// `delay_frames` : retard de la sortie de DFN par rapport à son entrée, en trames.
    pub fn new(delay_frames: usize) -> Self {
        Self {
            enabled: true,
            band_in: VoiceBands::new(),
            band_out: VoiceBands::new(),
            in_hist: VecDeque::with_capacity(delay_frames + 1),
            delay: delay_frames,
            acc_in: [0.0; NB],
            acc_out: [0.0; NB],
            n: 0,
            target_db: 0.0,
            gain_db: 0.0,
            acc_coef: (-1.0f64 / 150.0).exp(), // moyenne sur ~1,5 s de voix sûre
            gain_coef: (-1.0f32 / 50.0).exp(), // le gain suit en ~0,5 s
        }
    }

    pub fn gain_db(&self) -> f32 {
        if self.enabled { self.gain_db } else { 0.0 }
    }

    /// À appeler à chaque trame. `vad` peut être NaN (VAD non calculé) : on se fie alors au SNR seul.
    pub fn update(&mut self, input: &[f32], enhanced: &[f32], vad: f32, lsnr: f32) {
        let e = self.band_in.energy(input);
        self.in_hist.push_back(e);
        let e_out = self.band_out.energy(enhanced); // filtres tenus à jour à chaque trame
        if self.in_hist.len() <= self.delay {
            return;
        }
        let e_in = self.in_hist.pop_front().unwrap();
        let sure = if vad.is_nan() { lsnr > 15.0 } else { vad > 0.9 && lsnr > 12.0 };
        if sure && e_in.iter().sum::<f64>() > 1e-9 {
            let k = self.acc_coef;
            for b in 0..NB {
                self.acc_in[b] = k * self.acc_in[b] + (1.0 - k) * e_in[b];
                self.acc_out[b] = k * self.acc_out[b] + (1.0 - k) * e_out[b];
            }
            self.n = self.n.saturating_add(1);
            if self.n >= MIN_FRAMES {
                // perte de chaque bande ; une bande presque vide (micro qui coupe les aigus) ne compte pas
                let total: f64 = self.acc_in.iter().sum();
                let loss = (0..NB)
                    .filter(|&b| self.acc_in[b] > total * 1e-3)
                    .map(|b| 10.0 * (self.acc_in[b] / self.acc_out[b].max(1e-20)).log10())
                    .fold(f64::INFINITY, f64::min);
                if loss.is_finite() {
                    self.target_db = loss.clamp(0.0, MAX_DB as f64) as f32;
                }
            }
        }
        self.gain_db = self.target_db + (self.gain_db - self.target_db) * self.gain_coef;
    }

    /// Applique le gain à la trame, avec une rampe depuis celui de la trame précédente (pas de saut).
    pub fn apply(&mut self, frame: &mut [f32], prev_db: f32) {
        if !self.enabled {
            return;
        }
        let g0 = 10f32.powf(prev_db / 20.0);
        let g1 = 10f32.powf(self.gain_db / 20.0);
        let n = frame.len() as f32;
        for (i, x) in frame.iter_mut().enumerate() {
            *x *= g0 + (g1 - g0) * (i as f32 + 1.0) / n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Trame n de deux sinus (f1 à l'amplitude a1, f2 à a2), phase continue d'une trame à l'autre.
    fn tones(n: usize, f1: f32, a1: f32, f2: f32, a2: f32) -> Vec<f32> {
        (0..480)
            .map(|i| {
                let t = (n * 480 + i) as f32 / SR;
                a1 * (2.0 * std::f32::consts::PI * f1 * t).sin() + a2 * (2.0 * std::f32::consts::PI * f2 * t).sin()
            })
            .collect()
    }

    #[test]
    fn rattrape_une_perte_de_6_db() {
        let mut m = Makeup::new(3);
        for n in 0..500 {
            // voix à 600 Hz et 4 kHz, toutes deux à -6 dB
            m.update(&tones(n, 600.0, 0.1, 4000.0, 0.03), &tones(n, 600.0, 0.05, 4000.0, 0.015), 0.99, 20.0);
        }
        assert!((m.gain_db() - 6.02).abs() < 0.3, "{}", m.gain_db());
    }

    #[test]
    fn ignore_les_graves_retires() {
        // DFN retire un grave fort (100 Hz) et garde la voix (1 kHz) : rien à compenser
        let mut m = Makeup::new(3);
        for n in 0..500 {
            m.update(&tones(n, 100.0, 0.3, 1000.0, 0.05), &tones(n, 100.0, 0.0, 1000.0, 0.05), 0.99, 20.0);
        }
        assert!(m.gain_db() < 1.0, "{}", m.gain_db());
    }

    #[test]
    fn ne_monte_pas_les_aigus_au_dessus_de_l_original() {
        // DFN prend 7 dB au médium (600 Hz) mais rien aux aigus (4 kHz) : compenser 7 dB rendrait
        // les aigus 7 dB plus forts que l'original
        let mut m = Makeup::new(3);
        for n in 0..500 {
            m.update(&tones(n, 600.0, 0.1, 4000.0, 0.03), &tones(n, 600.0, 0.0447, 4000.0, 0.03), 0.99, 20.0);
        }
        assert!(m.gain_db() < 1.0, "{}", m.gain_db());
    }

    #[test]
    fn ignore_les_trames_douteuses() {
        let mut m = Makeup::new(3);
        for n in 0..500 {
            let (i, o) = (tones(n, 600.0, 0.1, 4000.0, 0.03), tones(n, 600.0, 0.01, 4000.0, 0.003));
            m.update(&i, &o, 0.5, 20.0); // VAD pas sûr
            m.update(&i, &o, 0.99, 2.0); // trop de bruit
        }
        assert_eq!(m.gain_db(), 0.0);
    }
}
