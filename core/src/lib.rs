//! nc-core : réduction de bruit du micro, 48 kHz mono, trames de 10 ms (480 échantillons).
//!
//! Chaîne : micro -> DeepFilterNet3 (retire le bruit mélangé à la voix)
//!                -> compensation du niveau de voix (makeup.rs)
//!                -> VoiceGuard (coupe ce qui n'est pas de la voix humaine entre les phrases)
//!                   + reconnaissance du locuteur (speaker.rs) : ne s'ouvre que pour TA voix
//!                     quand une empreinte vocale est chargée.
//! DFN est désactivé par défaut : sur le micro de l'utilisateur, il dégradait la voix à l'écoute.
//!
//! Interface « C » minimale, pensée pour un AudioWorklet : pas de wasm-bindgen, pas d'import JS,
//! aucune allocation côté JS par trame. Le JS écrit 480 échantillons dans `nc_input`, appelle
//! `nc_process`, lit 480 échantillons dans `nc_output`.

pub mod fbank;
pub mod guard;
pub mod makeup;
pub mod resample;
pub mod room;
pub mod speaker;
pub mod vad;

use std::collections::VecDeque;

#[cfg(feature = "dfn")]
use df::tract::{DfParams, DfTract, RuntimeParams};
#[cfg(feature = "dfn")]
use ndarray::{ArrayView2, ArrayViewMut2};

use guard::Guard;
use makeup::Makeup;
use resample::Decimator3;
use speaker::{SpeakerGate, SpeakerId, Who, EMB};
use vad::SileroVad;

pub const SAMPLE_RATE: usize = 48000;
pub const STATS_LEN: usize = 11;

/// Réglages modifiables pendant le traitement (`nc_set_param`).
#[repr(u32)]
#[derive(Clone, Copy, Debug)]
pub enum Param {
    DfnEnabled = 0,
    /// Atténuation maximale de DFN en dB (100 : illimitée).
    AttenLimDb = 1,
    /// Post-filtre de DFN (0 : désactivé, ~0.02 : plus agressif sur le bruit résiduel).
    PostFilterBeta = 2,
    GuardEnabled = 3,
    GuardThreshold = 4,
    GuardFloorDb = 5,
    GuardHangoverMs = 6,
    /// 1 : compense le niveau de voix perdu dans DFN.
    Makeup = 7,
    /// Durées d'ouverture et de fermeture de VoiceGuard (constantes de temps, en ms).
    GuardAttackMs = 8,
    GuardReleaseMs = 9,
}

impl Param {
    pub fn from_u32(v: u32) -> Option<Self> {
        use Param::*;
        Some(match v {
            0 => DfnEnabled,
            1 => AttenLimDb,
            2 => PostFilterBeta,
            3 => GuardEnabled,
            4 => GuardThreshold,
            5 => GuardFloorDb,
            6 => GuardHangoverMs,
            7 => Makeup,
            8 => GuardAttackMs,
            9 => GuardReleaseMs,
            _ => return None,
        })
    }
}

pub struct Processor {
    #[cfg(feature = "dfn")]
    df: DfTract,
    vad: SileroVad,
    decim: Decimator3,
    vad_buf: Vec<f32>,
    vad_prob: f32,
    guard: Guard,
    makeup: Makeup,
    speaker: Option<SpeakerGate>,
    /// Détecteur mis de côté pendant qu'il est désactivé (évite de le recharger).
    speaker_off: Option<SpeakerGate>,
    /// Retire le bruit de la pièce (profil enregistré pièce vide), si on l'a activé.
    room: Option<room::RoomFilter>,
    delay: VecDeque<f32>, // échantillons nettoyés en attente (avance de VoiceGuard)
    lookahead: usize,
    /// Décisions d'ouverture en attente (voir `VAD_LEAD`).
    decisions: VecDeque<bool>,
    hop: usize,
    dfn_enabled: bool,
    guard_enabled: bool,
    pub input: Vec<f32>,
    pub output: Vec<f32>,
    enhanced: Vec<f32>,
    /// [lsnr dB, proba voix, gain VoiceGuard, ouvert (0/1), niveau entrée dB, niveau sortie dB, latence ms,
    ///  réservé (temps de calcul, rempli par le worklet), compensation dB,
    ///  similarité avec ton empreinte (NaN si pas calculée), locuteur (0 inconnu, 1 toi, 2 autre)]
    pub stats: [f32; STATS_LEN],
}

fn rms_db(x: &[f32]) -> f32 {
    let e = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    10.0 * e.max(1e-12).log10()
}

/// Avance (trames de 10 ms) de l'ouverture sur la détection de voix : la porte s'ouvre 30 ms avant
/// le début du mot. Toute avance au-delà sert à la reconnaissance du locuteur : les décisions
/// d'ouverture attendent `lookahead - VAD_LEAD` trames, et quand le locuteur est reconnu comme
/// quelqu'un d'autre, celles encore en attente sont annulées : sa voix fuit d'autant moins.
/// (Retarder tout ensemble ne servait à rien : l'ouverture avançait d'autant, la fuite restait la même.)
pub const VAD_LEAD: usize = 3;

/// Atténuation maximale de DFN par défaut, en dB (voir `Processor::new`).
pub const DEFAULT_ATTEN_LIM_DB: f32 = 15.0;

impl Processor {
    /// `lookahead_frames` : avance de VoiceGuard, en trames de 10 ms (0 à 60 ; 3 conseillé sans
    /// empreinte vocale ; plus avec, pour réduire la fuite des autres voix, au prix de la latence).
    pub fn new(lookahead_frames: usize) -> anyhow_lite::Result<Self> {
        // DFN limité à 15 dB : sans limite (100), il « pince » la voix entre les syllabes et sur les
        // harmoniques faibles (mesuré sur micro : jusqu'à 50 % des tranches de 5 ms de voix à plus de
        // 10 dB sous l'original, voix qui fluctue et accroche). Les silences, eux, sont coupés par
        // VoiceGuard (-120 dB) : la limite ne laisse du bruit que sous la voix, où elle le masque.
        #[cfg(feature = "dfn")]
        let (df, hop, dfn_delay_frames) = {
            let rp = RuntimeParams::default_with_ch(1).with_atten_lim(DEFAULT_ATTEN_LIM_DB);
            let df = DfTract::new(DfParams::default(), &rp).map_err(anyhow_lite::msg)?;
            assert_eq!(df.sr, SAMPLE_RATE);
            let hop = df.hop_size;
            let d = (df.fft_size - df.hop_size + df.lookahead * df.hop_size) / df.hop_size;
            (df, hop, d)
        };
        #[cfg(not(feature = "dfn"))]
        let (hop, dfn_delay_frames) = (480, 0);
        let vad = SileroVad::new().map_err(anyhow_lite::msg)?;
        let lookahead = lookahead_frames.min(60);
        let mut p = Self {
            #[cfg(feature = "dfn")]
            df,
            vad,
            decim: Decimator3::new(),
            vad_buf: Vec::with_capacity(vad::WINDOW * 2),
            vad_prob: 0.0,
            guard: Guard::new(SAMPLE_RATE as f32),
            makeup: Makeup::new(dfn_delay_frames),
            speaker: None,
            speaker_off: None,
            room: None,
            delay: VecDeque::with_capacity((lookahead + 1) * 480),
            lookahead,
            decisions: VecDeque::with_capacity(32),
            hop,
            dfn_enabled: false,
            guard_enabled: true,
            input: vec![0.0; hop],
            output: vec![0.0; hop],
            enhanced: vec![0.0; hop],
            stats: [0.0; STATS_LEN],
        };
        p.reset_delay();
        Ok(p)
    }

    /// Charge (ou retire) ton empreinte vocale : VoiceGuard ne s'ouvre plus que pour ta voix.
    pub fn set_voice_print(&mut self, print: Option<[f32; EMB]>) -> anyhow_lite::Result<()> {
        self.speaker = match print {
            Some(p) => Some(SpeakerGate::new(p).map_err(anyhow_lite::msg)?),
            None => None,
        };
        Ok(())
    }

    /// Charge ton empreinte vocale avec des seuils adaptés à ta voix (`enroll_profile`).
    pub fn set_voice_profile(&mut self, print: [f32; EMB], me: f32, other: f32) -> anyhow_lite::Result<()> {
        let params = speaker::GateParams { me, other, ..Default::default() };
        self.speaker = Some(SpeakerGate::with_params(print, params).map_err(anyhow_lite::msg)?);
        Ok(())
    }

    /// Charge le détecteur « toi / pas toi » entraîné sur ta voix (fichier ONNX de tools/train_toi).
    pub fn set_toi_model(&mut self, onnx: &[u8]) -> anyhow_lite::Result<()> {
        self.speaker = Some(SpeakerGate::new_toi(onnx).map_err(anyhow_lite::msg)?);
        Ok(())
    }

    /// Comme `set_toi_model`, avec les seuils réglés à l'affinage (logits : toi, autre).
    pub fn set_toi_model_with(&mut self, onnx: &[u8], me: f32, other: f32) -> anyhow_lite::Result<()> {
        let mut g = SpeakerGate::new_toi(onnx).map_err(anyhow_lite::msg)?;
        g.params.me = me;
        g.params.other = other;
        self.speaker = Some(g);
        Ok(())
    }

    /// Active ou désactive la reconnaissance de ta voix sans recharger le modèle.
    pub fn set_speaker_enabled(&mut self, on: bool) {
        if on && self.speaker.is_none() {
            self.speaker = self.speaker_off.take();
        } else if !on && self.speaker.is_some() {
            self.speaker_off = self.speaker.take();
        }
    }

    /// Bruit de la pièce à retirer (`room::Learner`), ou `None` pour ne rien retirer.
    pub fn set_room(&mut self, profile: Option<&[f32]>) {
        self.room = profile.and_then(room::RoomFilter::new);
    }

    pub fn set_room_reduction_db(&mut self, db: f32) {
        if let Some(r) = self.room.as_mut() {
            r.set_reduction_db(db);
        }
    }

    pub fn speaker_gate(&mut self) -> Option<&mut SpeakerGate> {
        self.speaker.as_mut()
    }

    pub fn hop_size(&self) -> usize {
        self.hop
    }

    /// Retard total ajouté au son, en millisecondes.
    pub fn latency_ms(&self) -> f32 {
        let mut samples = 0;
        #[cfg(feature = "dfn")]
        if self.dfn_enabled {
            samples += self.df.fft_size - self.df.hop_size + self.df.lookahead * self.df.hop_size;
        }
        if self.guard_enabled {
            samples += self.lookahead * self.hop;
        }
        if self.room.is_some() {
            samples += room::HOP;
        }
        samples as f32 * 1000.0 / SAMPLE_RATE as f32
    }

    fn reset_delay(&mut self) {
        self.delay.clear();
        self.delay.extend(std::iter::repeat(0.0).take(self.lookahead * self.hop));
        self.decisions.clear();
        self.decisions.extend(std::iter::repeat(false).take(self.lookahead.saturating_sub(VAD_LEAD)));
    }

    pub fn set_param(&mut self, param: Param, value: f32) {
        match param {
            Param::DfnEnabled => self.dfn_enabled = cfg!(feature = "dfn") && value != 0.0,
            #[cfg(feature = "dfn")]
            Param::AttenLimDb => self.df.set_atten_lim(value.clamp(0.0, 100.0)),
            #[cfg(feature = "dfn")]
            Param::PostFilterBeta => self.df.set_pf_beta(value.clamp(0.0, 0.2)),
            #[cfg(not(feature = "dfn"))]
            Param::AttenLimDb | Param::PostFilterBeta => {}
            Param::GuardEnabled => {
                let on = value != 0.0;
                if on != self.guard_enabled {
                    self.guard_enabled = on;
                    self.guard.reset();
                    self.reset_delay();
                }
            }
            Param::GuardThreshold => self.guard.params.threshold = value.clamp(0.05, 0.99),
            Param::GuardAttackMs => self.guard.set_attack_ms(value),
            Param::GuardReleaseMs => self.guard.set_release_ms(value),
            Param::GuardFloorDb => self.guard.params.floor_db = value.clamp(-100.0, 0.0),
            Param::GuardHangoverMs => self.guard.params.hangover_frames = (value.clamp(0.0, 2000.0) / 10.0).round() as u32,
            Param::Makeup => self.makeup.enabled = value != 0.0,
        }
    }

    /// Traite `self.input` (une trame) vers `self.output`.
    pub fn process(&mut self) -> anyhow_lite::Result<()> {
        let in_db = rms_db(&self.input);
        // 1. DeepFilterNet3
        #[cfg(feature = "dfn")]
        let lsnr = if self.dfn_enabled {
            let noisy = ArrayView2::from_shape((1, self.hop), &self.input).unwrap();
            let enh = ArrayViewMut2::from_shape((1, self.hop), &mut self.enhanced).unwrap();
            self.df.process(noisy, enh).map_err(anyhow_lite::msg)?
        } else {
            self.enhanced.copy_from_slice(&self.input);
            f32::NAN
        };
        #[cfg(not(feature = "dfn"))]
        let lsnr = {
            self.enhanced.copy_from_slice(&self.input);
            f32::NAN
        };

        // 2. Silero VAD sur le signal nettoyé, ramené à 16 kHz (seulement avec VoiceGuard)
        let mut who = Who::Unknown;
        if self.guard_enabled {
            let before = self.vad_buf.len();
            self.decim.push(&self.enhanced, &mut self.vad_buf);
            if let Some(s) = self.speaker.as_mut() {
                s.push_audio(&self.vad_buf[before..]);
            }
            while self.vad_buf.len() >= vad::WINDOW {
                self.vad_prob = self.vad.process(&self.vad_buf[..vad::WINDOW]).map_err(anyhow_lite::msg)?;
                self.vad_buf.drain(..vad::WINDOW);
            }
            // 2b. Est-ce ta voix ? (seulement avec une empreinte chargée)
            if let Some(s) = self.speaker.as_mut() {
                // seuil du filtre plus bas que 0,5 (voix faible) : l'analyse du locuteur suit, sinon une
                // voix assez forte pour ouvrir ne serait jamais vérifiée
                who = s.frame(self.vad_prob >= self.guard.params.threshold.min(0.5)).map_err(anyhow_lite::msg)?;
            }
        } else {
            self.vad_prob = f32::NAN;
        }
        let spk_score = self.speaker.as_ref().map_or(f32::NAN, |s| s.score);

        // 3. Compensation du niveau de voix perdu dans DFN
        let makeup_db = if self.dfn_enabled {
            let prev = self.makeup.gain_db();
            self.makeup.update(&self.input, &self.enhanced, self.vad_prob, lsnr);
            self.makeup.apply(&mut self.enhanced, prev);
            self.makeup.gain_db()
        } else {
            0.0
        };

        // 3b. Bruit de la pièce. Après les détecteurs, exprès : ils jugent le son d'origine, donc
        // l'option ne change rien à l'ouverture de la porte.
        if let Some(r) = self.room.as_mut() {
            r.process(&mut self.enhanced);
        }

        if !self.guard_enabled {
            self.output.copy_from_slice(&self.enhanced);
            self.stats = [lsnr, f32::NAN, 1.0, 1.0, in_db, rms_db(&self.output), self.latency_ms(), 0.0, makeup_db, f32::NAN, 0.0];
            return Ok(());
        }

        // 4. Décision sur la trame la plus récente, appliquée à la trame retardée
        let lsnr_for_guard = if lsnr.is_nan() { 0.0 } else { lsnr };
        let open = self.guard.decide(self.vad_prob, lsnr_for_guard, who == Who::Other);
        // file d'échantillons : `lookahead` trames d'avance
        self.delay.extend(self.enhanced.iter().copied());
        for (o, x) in self.output.iter_mut().zip(self.delay.drain(..self.hop)) {
            *o = x;
        }
        if who == Who::Other {
            self.decisions.iter_mut().for_each(|d| *d = false); // pas encore joué : on le coupe aussi
        }
        self.decisions.push_back(open);
        let applied = self.decisions.pop_front().unwrap_or(open);
        let gain = self.guard.apply(&mut self.output, applied);
        self.stats = [lsnr, self.vad_prob, gain, open as u8 as f32, in_db, rms_db(&self.output), self.latency_ms(), 0.0, makeup_db, spk_score, who as u8 as f32];
        Ok(())
    }
}

/// Empreinte vocale tirée d'un enregistrement de ta voix (48 kHz mono, au moins ~20 s de parole).
/// Renvoie l'empreinte et le nombre de tranches de 1 s de voix utilisées.
pub fn enroll(x48k: &[f32]) -> anyhow_lite::Result<Option<([f32; EMB], usize)>> {
    let mut decim = Decimator3::new();
    let mut x16 = Vec::with_capacity(x48k.len() / 3 + 16);
    for c in x48k.chunks(480) {
        decim.push(c, &mut x16);
    }
    let mut vad = SileroVad::new().map_err(anyhow_lite::msg)?;
    let voiced: Vec<bool> = x16
        .chunks_exact(vad::WINDOW)
        .map(|w| vad.process(w).map(|p| p >= 0.5))
        .collect::<Result<_, _>>()
        .map_err(anyhow_lite::msg)?;
    SpeakerId::new().map_err(anyhow_lite::msg)?.enroll(&x16, &voiced).map_err(anyhow_lite::msg)
}

/// Inscription d'une voix : empreinte, nombre de tranches de 1 s de voix, seuils (toi, autre).
pub struct VoiceProfile {
    pub print: [f32; EMB],
    pub slices: usize,
    pub me: f32,
    pub other: f32,
}

/// Comme `enroll`, avec des seuils calculés sur la voix inscrite (48 kHz mono).
pub fn enroll_profile(x48k: &[f32]) -> anyhow_lite::Result<Option<VoiceProfile>> {
    let mut decim = Decimator3::new();
    let mut x16 = Vec::with_capacity(x48k.len() / 3 + 16);
    for c in x48k.chunks(480) {
        decim.push(c, &mut x16);
    }
    let mut vad = SileroVad::new().map_err(anyhow_lite::msg)?;
    let voiced: Vec<bool> = x16
        .chunks_exact(vad::WINDOW)
        .map(|w| vad.process(w).map(|p| p >= 0.5))
        .collect::<Result<_, _>>()
        .map_err(anyhow_lite::msg)?;
    let mut id = SpeakerId::new().map_err(anyhow_lite::msg)?;
    let Some((print, slices)) = id.enroll(&x16, &voiced).map_err(anyhow_lite::msg)? else { return Ok(None) };
    let own = id.slice_scores(&x16, &voiced, &print).map_err(anyhow_lite::msg)?;
    let p = speaker::calibrate(&own);
    Ok(Some(VoiceProfile { print, slices, me: p.me, other: p.other }))
}

/// Erreurs sans dépendance : un simple message.
pub mod anyhow_lite {
    pub type Result<T> = std::result::Result<T, String>;
    pub fn msg<E: std::fmt::Display>(e: E) -> String {
        e.to_string()
    }
}

// ---------------------------------------------------------------------------------------------
// Interface C (wasm)
// ---------------------------------------------------------------------------------------------

/// Crée le traitement. Renvoie null en cas d'échec (modèle illisible…).
#[no_mangle]
pub extern "C" fn nc_create(lookahead_frames: u32) -> *mut Processor {
    match Processor::new(lookahead_frames as usize) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `p` vient de `nc_create` et n'a pas déjà été libéré.
#[no_mangle]
pub unsafe extern "C" fn nc_destroy(p: *mut Processor) {
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

/// # Safety
/// `p` vient de `nc_create`.
#[no_mangle]
pub unsafe extern "C" fn nc_frame_len(p: *mut Processor) -> u32 {
    (*p).hop as u32
}

/// # Safety
/// `p` vient de `nc_create`.
#[no_mangle]
pub unsafe extern "C" fn nc_input(p: *mut Processor) -> *mut f32 {
    (*p).input.as_mut_ptr()
}

/// # Safety
/// `p` vient de `nc_create`.
#[no_mangle]
pub unsafe extern "C" fn nc_output(p: *mut Processor) -> *const f32 {
    (*p).output.as_ptr()
}

/// # Safety
/// `p` vient de `nc_create`.
#[no_mangle]
pub unsafe extern "C" fn nc_stats(p: *mut Processor) -> *const f32 {
    (*p).stats.as_ptr()
}

/// Renvoie 0 si tout va bien, -1 en cas d'erreur (la sortie est alors une copie de l'entrée).
/// # Safety
/// `p` vient de `nc_create`.
#[no_mangle]
pub unsafe extern "C" fn nc_process(p: *mut Processor) -> i32 {
    let p = &mut *p;
    match p.process() {
        Ok(()) => 0,
        Err(_) => {
            let (i, o) = (&p.input, &mut p.output);
            o.copy_from_slice(i);
            -1
        }
    }
}

/// # Safety
/// `p` vient de `nc_create`.
#[no_mangle]
pub unsafe extern "C" fn nc_set_param(p: *mut Processor, param: u32, value: f32) -> i32 {
    match Param::from_u32(param) {
        Some(param) => {
            (*p).set_param(param, value);
            0
        }
        None => -1,
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_rand {
    // Jamais utilisé pour de la sécurité : voir Cargo.toml.
    fn fill(buf: &mut [u8]) -> Result<(), getrandom::Error> {
        static mut STATE: u64 = 0x9E37_79B9_7F4A_7C15;
        for b in buf {
            // xorshift64 ; le worklet est mono-thread
            unsafe {
                STATE ^= STATE << 13;
                STATE ^= STATE >> 7;
                STATE ^= STATE << 17;
                *b = STATE as u8;
            }
        }
        Ok(())
    }
    getrandom::register_custom_getrandom!(fill);
}

/// Retard ajouté par le traitement, en ms (hors tamponnage du worklet).
/// # Safety
/// `p` vient de `nc_create`.
#[no_mangle]
pub unsafe extern "C" fn nc_latency_ms(p: *mut Processor) -> f32 {
    (*p).latency_ms()
}
