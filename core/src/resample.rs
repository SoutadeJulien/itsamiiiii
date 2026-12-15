//! Passage de 48 kHz à 16 kHz (fréquence de Silero VAD) : filtre passe-bas FIR puis un échantillon sur trois.
//! Le filtre (sinus cardinal fenêtré par Blackman, 63 coefficients, coupure à 7,2 kHz) évite le repliement :
//! sans lui, les aigus (sifflantes, bruit de clavier) se replieraient dans la bande de la voix et tromperaient le VAD.

const TAPS: usize = 63;
const FACTOR: usize = 3;

pub struct Decimator3 {
    coefs: [f32; TAPS],
    hist: [f32; TAPS], // historique circulaire des échantillons à 48 kHz
    pos: usize,
    phase: usize,
}

impl Default for Decimator3 {
    fn default() -> Self {
        Self::new()
    }
}

impl Decimator3 {
    pub fn new() -> Self {
        let fc = 7200.0 / 48000.0; // coupure normalisée
        let mid = (TAPS - 1) as f64 / 2.0;
        let mut coefs = [0f32; TAPS];
        let mut sum = 0.0;
        for (i, c) in coefs.iter_mut().enumerate() {
            let n = i as f64 - mid;
            let sinc = if n == 0.0 { 2.0 * fc } else { (2.0 * std::f64::consts::PI * fc * n).sin() / (std::f64::consts::PI * n) };
            let w = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (TAPS - 1) as f64).cos()
                + 0.08 * (4.0 * std::f64::consts::PI * i as f64 / (TAPS - 1) as f64).cos();
            let v = sinc * w;
            sum += v;
            *c = v as f32;
        }
        for c in coefs.iter_mut() {
            *c /= sum as f32; // gain unité en continu
        }
        Self { coefs, hist: [0.0; TAPS], pos: 0, phase: 0 }
    }

    /// Ajoute des échantillons à 48 kHz ; pousse dans `out` ceux à 16 kHz.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        for &x in input {
            self.hist[self.pos] = x;
            self.pos = (self.pos + 1) % TAPS;
            self.phase += 1;
            if self.phase == FACTOR {
                self.phase = 0;
                // convolution : hist[pos] est l'échantillon le plus ancien
                let mut acc = 0f32;
                let (old, new) = self.hist.split_at(self.pos);
                let (c_new, c_old) = self.coefs.split_at(new.len());
                for (h, c) in new.iter().zip(c_new) {
                    acc += h * c;
                }
                for (h, c) in old.iter().zip(c_old) {
                    acc += h * c;
                }
                out.push(acc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_rms(freq: f32) -> f32 {
        let mut d = Decimator3::new();
        let input: Vec<f32> = (0..48000).map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / 48000.0).sin()).collect();
        let mut out = Vec::new();
        d.push(&input, &mut out);
        assert_eq!(out.len(), 16000);
        let tail = &out[1000..];
        (tail.iter().map(|x| x * x).sum::<f32>() / tail.len() as f32).sqrt()
    }

    #[test]
    fn passe_la_voix_coupe_les_aigus() {
        let pass = tone_rms(1000.0);
        assert!((pass - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.02, "1 kHz : {pass}");
        let stop = tone_rms(12000.0); // se replierait à 4 kHz sans filtre
        assert!(stop < 0.01, "12 kHz : {stop}");
    }
}
