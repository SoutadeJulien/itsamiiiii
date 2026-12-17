//! VoiceGuard : coupe ce qui reste après DeepFilterNet quand personne ne parle.
//!
//! DeepFilterNet3 retire très bien le bruit *mélangé* à la voix (aspirateur, ventilateur, rue),
//! mais il laisse parfois passer, entre deux phrases, des sons « vocaux » ou brefs qu'il n'a pas
//! classés comme bruit : miaulement, chien, objet qui tombe, porte, rire de la télé…
//! VoiceGuard décide, toutes les 10 ms, si le signal nettoyé contient une voix humaine :
//!   - probabilité de Silero VAD calculée sur la sortie de DFN (déjà débarrassée du bruit de fond,
//!     donc beaucoup plus fiable que sur le son brut) ;
//!   - SNR local estimé par DFN : quand DFN pense qu'il n'y a surtout que du bruit (< -5 dB),
//!     il faut une probabilité de voix plus forte pour ouvrir ;
//!   - hystérésis (seuil d'ouverture > seuil de maintien) et maintien de 200 ms après la dernière
//!     trame de voix : les fins de mots et les consonnes faibles ne sont pas mangées ;
//!   - avance (lookahead) : le son est retardé de quelques trames, et la décision prise sur la trame
//!     la plus récente s'applique à la trame retardée. Le gain s'ouvre donc *avant* le début du mot :
//!     pas de première syllabe tronquée, malgré les 32 ms que met le VAD à réagir.
//! Le gain est lissé échantillon par échantillon (par défaut, ouverture en ~3 ms et fermeture en ~60 ms) :
//! pas de clic.

const EARLY_VAD: f32 = 0.25;
const EARLY_LSNR: f32 = 20.0;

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
    pub fn decide(&mut self, vad_prob: f32, lsnr: f32, block: bool) -> bool {
        if block {
            self.hang = 0;
            self.open = false;
            return false;
        }
        let p = &self.params;
        // DFN ne voit que du bruit : on exige plus de certitude du VAD
        // Mesuré : la vraie voix sort à ~1,0 du VAD (10e centile 0,9) ; bébé, aspirateur, chocs
        // trompent Silero vers 0,7-0,8. On ouvre donc haut, et on maintient bas (fins de mots).
        let thr_open = if lsnr < -5.0 { (p.threshold + 0.1).min(0.97) } else { p.threshold };
        let thr_keep = (p.threshold - 0.35).max(0.1);
        // Début de phrase : Silero met 30 à 130 ms à dépasser le seuil (mesuré sur micro : 0,25 puis
        // 0,5-0,8 pendant les premières syllabes), plus que l'avance de 30 ms : le premier mot était
        // coupé. Quand DFN est sûr d'entendre une voix (SNR local >= 20 dB), une probabilité modeste
        // suffit. Sur les bruits de test (ESC-50), ça n'ouvre pas plus souvent.
        let early = vad_prob >= EARLY_VAD && lsnr >= EARLY_LSNR;
        let speech = early || vad_prob >= thr_open || (self.open && vad_prob >= thr_keep);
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
