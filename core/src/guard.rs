//! VoiceGuard : coupe le micro quand personne ne parle.
//!
//! Toutes les 10 ms, on décide si le son contient une voix humaine :
//!   - probabilité de voix de Silero VAD ;
//!   - hystérésis (seuil d'ouverture > seuil de maintien) et maintien de 200 ms après la dernière
//!     trame de voix : les fins de mots et les consonnes faibles ne sont pas mangées ;
//!   - avance (lookahead) : le son est retardé de quelques trames, et la décision prise sur la trame
//!     la plus récente s'applique à la trame retardée. Le gain s'ouvre donc *avant* le début du mot,
//!     malgré le temps que met le VAD à réagir (voir `VAD_LEAD` dans lib.rs).
//! Le gain est lissé échantillon par échantillon (par défaut, ouverture en ~3 ms et fermeture en ~60 ms) :
//! pas de clic.

pub struct GuardParams {
    /// Seuil de probabilité de voix pour ouvrir (0..1).
    pub threshold: f32,
    /// Atténuation quand fermé, en dB (négatif). -100 : silence total.
    pub floor_db: f32,
    /// Maintien après la dernière trame de voix, en trames de 10 ms.
    pub hangover_frames: u32,
}

impl Default for GuardParams {
    fn default() -> Self {
        Self { threshold: 0.85, floor_db: -60.0, hangover_frames: 20 }
    }
}

pub struct Guard {
    pub params: GuardParams,
    hang: u32,
    open: bool,
    gain: f32,
    attack: f32,
    release: f32,
    sample_rate: f32,
}

pub const ATTACK_MS: f32 = 3.0;
pub const RELEASE_MS: f32 = 60.0;

impl Guard {
    pub fn new(sample_rate: f32) -> Self {
        let mut g = Self { params: GuardParams::default(), hang: 0, open: false, gain: 0.0, attack: 0.0, release: 0.0, sample_rate };
        g.set_attack_ms(ATTACK_MS);
        g.set_release_ms(RELEASE_MS);
        g
    }

    fn coef(&self, ms: f32) -> f32 {
        (-1.0 / (ms.clamp(0.5, 5000.0) * 0.001 * self.sample_rate)).exp()
    }

    pub fn set_attack_ms(&mut self, ms: f32) {
        self.attack = self.coef(ms);
    }

    pub fn set_release_ms(&mut self, ms: f32) {
        self.release = self.coef(ms);
    }

    /// Décision pour la trame la plus récente. `block` : la voix entendue n'est pas la tienne
    /// (reconnaissance du locuteur) : fermeture immédiate, sans maintien.
    pub fn decide(&mut self, vad_prob: f32, block: bool) -> bool {
        if block {
            self.hang = 0;
            self.open = false;
            return false;
        }
        let p = &self.params;
        // Mesuré : la vraie voix sort à ~1,0 du VAD (10e centile 0,9) ; bébé, aspirateur, chocs
        // trompent Silero vers 0,7-0,8. On ouvre donc haut, et on maintient bas (fins de mots).
        let thr_keep = (p.threshold - 0.35).max(0.1);
        let speech = vad_prob >= p.threshold || (self.open && vad_prob >= thr_keep);
        if speech {
            self.hang = p.hangover_frames.max(1);
        } else {
            self.hang = self.hang.saturating_sub(1);
        }
        self.open = self.hang > 0;
        self.open
    }

    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Applique le gain lissé à une trame (déjà retardée).
    /// `open` : décision à appliquer à cette trame (celle de `decide`, éventuellement retardée).
    pub fn apply(&mut self, frame: &mut [f32], open: bool) -> f32 {
        let floor = 10f32.powf(self.params.floor_db / 20.0);
        let target = if open { 1.0 } else { floor };
        let coef = if target > self.gain { self.attack } else { self.release };
        for x in frame.iter_mut() {
            self.gain = target + (self.gain - target) * coef;
            *x *= self.gain;
        }
        self.gain
    }

    pub fn reset(&mut self) {
        self.hang = 0;
        self.open = false;
        self.gain = 0.0;
    }
}
