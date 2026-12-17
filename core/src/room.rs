//! Bruit de la pièce : on enregistre quelques secondes de pièce vide, puis on retire ce bruit-là de
//! tout ce qui sort du micro, y compris sous la voix (filtre de Wiener, profil de bruit fixe).
//!
//! Contrairement à DeepFilterNet, rien n'est deviné : seules les fréquences proches du niveau
//! enregistré sont baissées, et jamais de plus de `reduction` dB. Conséquence : seuls les bruits
//! constants (ventilateur, souffle, ronflement) partent, pas un clavier ni une porte.
//! STFT de 20 ms, pas de 10 ms, fenêtre racine de Hann : 10 ms de retard.
use std::sync::Arc;

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

pub const HOP: usize = 480;
const NFFT: usize = 2 * HOP;
pub const BINS: usize = NFFT / 2 + 1;
/// Marge sur le niveau de bruit enregistré.
const BETA: f32 = 1.5;
/// Mémoire du rapport signal/bruit d'une trame à l'autre (évite le bruit « musical »).
const ALPHA: f32 = 0.8;
/// Réduction par défaut, en dB.
pub const REDUCTION_DB: f32 = 10.0;

struct Analysis {
    fwd: Arc<dyn RealToComplex<f32>>,
    win: Vec<f32>,
    hist: Vec<f32>,
    scratch: Vec<f32>,
    spec: Vec<Complex32>,
    power: Vec<f32>,
}

impl Analysis {
    fn new() -> Self {
        Self {
            fwd: RealFftPlanner::<f32>::new().plan_fft_forward(NFFT),
            win: (0..NFFT).map(|i| (0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / NFFT as f32).cos()).sqrt()).collect(),
            hist: vec![0.0; NFFT],
            scratch: vec![0.0; NFFT],
            spec: vec![Complex32::default(); BINS],
            power: vec![0.0; BINS],
        }
    }

    /// Spectre de la fenêtre courante, et sa puissance lissée sur 3 cases.
    fn push(&mut self, x: &[f32]) {
        self.hist.copy_within(HOP.., 0);
        self.hist[HOP..].copy_from_slice(x);
        for (s, (h, w)) in self.scratch.iter_mut().zip(self.hist.iter().zip(&self.win)) {
            *s = h * w;
        }
        self.fwd.process(&mut self.scratch, &mut self.spec).unwrap();
        for k in 0..BINS {
            let (a, b) = (k.saturating_sub(1), (k + 1).min(BINS - 1));
            self.power[k] = (self.spec[a].norm_sqr() + self.spec[k].norm_sqr() + self.spec[b].norm_sqr()) / 3.0;
        }
    }
}

/// Apprend le bruit de la pièce vide.
pub struct Learner {
    an: Analysis,
    frames: Vec<Vec<f32>>,
    skip: u32,
}

impl Default for Learner {
    fn default() -> Self {
        Self { an: Analysis::new(), frames: Vec::new(), skip: 5 }
    }
}

impl Learner {
    pub fn push(&mut self, x: &[f32]) {
        self.an.push(x);
        if self.skip > 0 {
            self.skip -= 1; // fenêtre pas encore remplie, filtres en amont pas encore stables
        } else {
            self.frames.push(self.an.power.clone());
        }
    }

    /// Niveau typique de chaque fréquence : la médiane, qu'un bruit bref (chaise, toux) ne fausse pas.
    pub fn finish(self) -> Option<Vec<f32>> {
        let n = self.frames.len();
        if n < 50 {
            return None;
        }
        let mut col = vec![0.0f32; n];
        Some(
            (0..BINS)
                .map(|k| {
                    for (c, f) in col.iter_mut().zip(&self.frames) {
                        *c = f[k];
                    }
                    *col.select_nth_unstable_by(n / 2, |a, b| a.total_cmp(b)).1 * MEDIAN_TO_MEAN
                })
                .collect(),
        )
    }
}

/// Moyenne / médiane de la puissance d'un bruit gaussien, lissée sur 3 cases voisines (corrélées par la fenêtre).
const MEDIAN_TO_MEAN: f32 = 1.2;

/// Retire le bruit appris.
pub struct RoomFilter {
    an: Analysis,
    inv: Arc<dyn ComplexToReal<f32>>,
    noise: Vec<f32>,
    snr: Vec<f32>,
    ola: Vec<f32>,
    /// Gain minimal.
    floor: f32,
}

impl RoomFilter {
    pub fn new(profile: &[f32]) -> Option<Self> {
        if profile.len() != BINS || profile.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return None;
        }
        Some(Self {
            an: Analysis::new(),
            inv: RealFftPlanner::<f32>::new().plan_fft_inverse(NFFT),
            noise: profile.iter().map(|v| v * BETA + 1e-12).collect(),
            snr: vec![0.0; BINS],
            ola: vec![0.0; NFFT],
            floor: 10f32.powf(-REDUCTION_DB / 20.0),
        })
    }

    pub fn set_reduction_db(&mut self, db: f32) {
        self.floor = 10f32.powf(-db.clamp(0.0, 40.0) / 20.0);
    }

    /// Traite 10 ms sur place (10 ms de retard).
    pub fn process(&mut self, x: &mut [f32]) {
        self.an.push(x);
        for k in 0..BINS {
            let post = self.an.power[k] / self.noise[k];
            let prio = ALPHA * self.snr[k] + (1.0 - ALPHA) * (post - 1.0).max(0.0);
            let g = (prio / (1.0 + prio)).max(self.floor);
            self.snr[k] = g * g * post;
            self.an.spec[k] *= g;
        }
        self.an.spec[0].im = 0.0;
        self.an.spec[BINS - 1].im = 0.0;
        self.inv.process(&mut self.an.spec, &mut self.an.scratch).unwrap();
        for i in 0..NFFT {
            self.ola[i] += self.an.scratch[i] * self.an.win[i] / NFFT as f32;
        }
        x.copy_from_slice(&self.ola[..HOP]);
        self.ola.copy_within(HOP.., 0);
        self.ola[HOP..].fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(seed: &mut u32, amp: f32) -> Vec<f32> {
        (0..HOP)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (*seed as f32 / u32::MAX as f32 - 0.5) * amp
            })
            .collect()
    }
    fn db(x: &[f32]) -> f32 {
        10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).log10()
    }

    #[test]
    fn baisse_le_bruit_appris_et_garde_le_reste() {
        let mut s = 1;
        let mut l = Learner::default();
        (0..500).for_each(|_| l.push(&noise(&mut s, 0.01)));
        let p = l.finish().unwrap();
        let mut f = RoomFilter::new(&p).unwrap();
        let (mut i, mut o) = (Vec::new(), Vec::new());
        for _ in 0..300 {
            let mut x = noise(&mut s, 0.01);
            i.extend_from_slice(&x);
            f.process(&mut x);
            o.extend_from_slice(&x);
        }
        let d = db(&o[4800..]) - db(&i[4800..]);
        assert!((-10.5..-7.0).contains(&d), "bruit : {d} dB");
        // un son bien plus fort que le bruit passe intact, avec exactement 10 ms de retard
        let tone = |n: usize| 0.3 * (n as f32 * 0.05).sin();
        let mut f = RoomFilter::new(&p).unwrap();
        let mut err = 0.0f32;
        for t in 0..100 {
            let mut x: Vec<f32> = (0..HOP).map(|i| tone(t * HOP + i)).collect();
            f.process(&mut x);
            if t > 20 {
                err = x.iter().enumerate().fold(err, |e, (i, v)| e.max((v - tone((t - 1) * HOP + i)).abs()));
            }
        }
        assert!(err < 0.01, "écart {err}");
    }
}
