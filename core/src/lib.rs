//! nc-core : filtre de voix du micro, 48 kHz mono, trames de 10 ms (480 échantillons).
//!
//! Chaîne : [bruit de la pièce (room.rs), optionnel]
//!          -> VoiceGuard (guard.rs) : coupe ce qui n'est pas de la voix humaine entre les phrases
//!             + reconnaissance du locuteur (speaker.rs) : coupe les voix qu'on a choisi de couper.
//! L'anti-écho est en amont, dans l'appli (app/src/echo.rs).
//! DeepFilterNet3 a été retiré : sur le micro de l'utilisateur, il dégradait la voix à l'écoute.

pub mod fbank;
pub mod guard;
pub mod resample;
pub mod room;
pub mod speaker;
pub mod vad;

use std::collections::VecDeque;

use guard::Guard;
use resample::Decimator3;
use speaker::{SpeakerGate, SpeakerId, Who, EMB};
use vad::SileroVad;

pub const SAMPLE_RATE: usize = 48000;
/// Taille d'une trame : 10 ms.
pub const HOP: usize = 480;

/// Réglages modifiables pendant le traitement (`Processor::set_param`).
#[derive(Clone, Copy, Debug)]
pub enum Param {
    GuardEnabled,
    GuardThreshold,
    GuardFloorDb,
    GuardHangoverMs,
    /// Durées d'ouverture et de fermeture de VoiceGuard (constantes de temps, en ms).
    GuardAttackMs,
    GuardReleaseMs,
}

/// Mesures de la dernière trame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Probabilité de voix (NaN sans VoiceGuard).
    pub vad: f32,
    /// Gain appliqué par VoiceGuard.
    pub gain: f32,
    /// Décision d'ouverture sur la trame la plus récente.
    pub open: bool,
    pub in_db: f32,
    pub out_db: f32,
    /// Similarité avec la voix reconnue (NaN si pas calculée).
    pub spk_score: f32,
    pub who: Who,
}

pub struct Processor {
    vad: SileroVad,
    decim: Decimator3,
    vad_buf: Vec<f32>,
    vad_prob: f32,
    guard: Guard,
    speaker: Option<SpeakerGate>,
    /// Détecteur mis de côté pendant qu'il est désactivé (évite de le recharger).
    speaker_off: Option<SpeakerGate>,
    /// Retire le bruit de la pièce (profil enregistré pièce vide), si on l'a activé.
    room: Option<room::RoomFilter>,
    delay: VecDeque<f32>, // échantillons nettoyés en attente (avance de VoiceGuard)
    lookahead: usize,
    /// Décisions d'ouverture en attente (voir `VAD_LEAD`).
    decisions: VecDeque<bool>,
    guard_enabled: bool,
    pub input: [f32; HOP],
    pub output: [f32; HOP],
    work: [f32; HOP],
    pub stats: Stats,
}

fn rms_db(x: &[f32]) -> f32 {
    let e = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    10.0 * e.max(1e-12).log10()
}

/// Avance (trames de 10 ms) de l'ouverture sur la détection de voix : la porte s'ouvre 80 ms avant
/// que Silero ne dépasse le seuil (bornée par le lookahead). Silero met 30 à 130 ms à réagir au début
/// d'une phrase : avec 30 ms, mesuré sur test_conversation (lookahead 150 ms), 2 débuts de phrase sur 7
/// perdaient 6 et 73 dB sur leurs 50 premières ms ; avec 80 ms, aucun. Sans coût mesuré : fuite des
/// autres voix inchangée (0,1 dB), sortie identique sur 33 bruits d'ESC-50.
/// Toute avance au-delà sert à la reconnaissance du locuteur : les décisions
/// d'ouverture attendent `lookahead - VAD_LEAD` trames, et quand le locuteur est reconnu comme
/// quelqu'un d'autre, celles encore en attente sont annulées : sa voix fuit d'autant moins.
/// (Retarder tout ensemble ne servait à rien : l'ouverture avançait d'autant, la fuite restait la même.)
pub const VAD_LEAD: usize = 8;

impl Processor {
    /// `lookahead_frames` : avance de VoiceGuard, en trames de 10 ms (0 à 60). Au moins `VAD_LEAD`,
    /// sinon les débuts de phrase sont coupés ; plus avec la reconnaissance des voix, pour réduire la
    /// fuite des autres voix, au prix de la latence.
    pub fn new(lookahead_frames: usize) -> anyhow_lite::Result<Self> {
        let vad = SileroVad::new().map_err(anyhow_lite::msg)?;
        let lookahead = lookahead_frames.min(60);
        let mut p = Self {
            vad,
            decim: Decimator3::new(),
            vad_buf: Vec::with_capacity(vad::WINDOW * 2),
            vad_prob: 0.0,
            guard: Guard::new(SAMPLE_RATE as f32),
            speaker: None,
            speaker_off: None,
            room: None,
            delay: VecDeque::with_capacity((lookahead + 1) * HOP),
            lookahead,
            decisions: VecDeque::with_capacity(64),
            guard_enabled: true,
            input: [0.0; HOP],
            output: [0.0; HOP],
            work: [0.0; HOP],
            stats: Stats::default(),
        };
        p.reset_delay();
        Ok(p)
    }

    /// Charge les voix enregistrées (aucune : la porte s'ouvre pour toutes les voix).
    /// `live` : traitement en temps réel (voir `SpeakerGate::new`).
    pub fn set_voices(&mut self, voices: Vec<speaker::Voice>, live: bool) -> anyhow_lite::Result<()> {
        self.speaker_off = None;
        self.speaker = if voices.is_empty() { None } else { Some(SpeakerGate::new(voices, live).map_err(anyhow_lite::msg)?) };
        Ok(())
    }

    /// Quelles voix passent (`cut` : un bit par identifiant, 1 = coupée), et `strict` : couper aussi les
    /// voix non enregistrées. Sans rien à couper, la reconnaissance s'arrête (modèles gardés).
    pub fn set_voice_rules(&mut self, cut: u64, strict: bool) {
        let Some(g) = self.speaker.as_mut().or(self.speaker_off.as_mut()) else { return };
        g.strict = strict;
        let mut any = false;
        for v in &mut g.voices {
            v.pass = cut >> v.id & 1 == 0;
            any |= !v.pass;
        }
        self.set_speaker_enabled(strict || any);
    }

    /// Identifiant de la voix enregistrée qu'on entend (0 : aucune).
    pub fn heard(&self) -> u32 {
        if self.guard_enabled { self.speaker.as_ref().map_or(0, |s| s.heard) } else { 0 }
    }

    /// Active ou désactive la reconnaissance des voix sans recharger les modèles.
    fn set_speaker_enabled(&mut self, on: bool) {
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

    /// Retard total ajouté au son, en millisecondes.
    pub fn latency_ms(&self) -> f32 {
        let mut samples = 0;
        if self.guard_enabled {
            samples += self.lookahead * HOP;
        }
        if self.room.is_some() {
            samples += room::HOP;
        }
        samples as f32 * 1000.0 / SAMPLE_RATE as f32
    }

    fn reset_delay(&mut self) {
        self.delay.clear();
        self.delay.extend(std::iter::repeat(0.0).take(self.lookahead * HOP));
        self.decisions.clear();
        self.decisions.extend(std::iter::repeat(false).take(self.lookahead.saturating_sub(VAD_LEAD)));
    }

    pub fn set_param(&mut self, param: Param, value: f32) {
        match param {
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
        }
    }

    /// Traite `self.input` (une trame) vers `self.output`.
    pub fn process(&mut self) -> anyhow_lite::Result<()> {
        let in_db = rms_db(&self.input);
        self.work = self.input;

        // 1. Silero VAD sur le son d'origine, ramené à 16 kHz (seulement avec VoiceGuard)
        let mut who = Who::Unknown;
        if self.guard_enabled {
            let before = self.vad_buf.len();
            self.decim.push(&self.work, &mut self.vad_buf);
            if let Some(s) = self.speaker.as_mut() {
                s.push_audio(&self.vad_buf[before..]);
            }
            while self.vad_buf.len() >= vad::WINDOW {
                self.vad_prob = self.vad.process(&self.vad_buf[..vad::WINDOW]).map_err(anyhow_lite::msg)?;
                self.vad_buf.drain(..vad::WINDOW);
            }
            // 1b. Qui parle ? (seulement avec des voix enregistrées)
            if let Some(s) = self.speaker.as_mut() {
                // seuil du filtre plus bas que 0,5 (voix faible) : l'analyse du locuteur suit, sinon une
                // voix assez forte pour ouvrir ne serait jamais vérifiée
                who = s.frame(self.vad_prob >= self.guard.params.threshold.min(0.5)).map_err(anyhow_lite::msg)?;
            }
        } else {
            self.vad_prob = f32::NAN;
        }
        let spk_score = self.speaker.as_ref().map_or(f32::NAN, |s| s.score);

        // 2. Bruit de la pièce. Après les détecteurs, exprès : ils jugent le son d'origine, donc
        // l'option ne change rien à l'ouverture de la porte.
        if let Some(r) = self.room.as_mut() {
            r.process(&mut self.work);
        }

        if !self.guard_enabled {
            self.output = self.work;
            self.stats = Stats { vad: f32::NAN, gain: 1.0, open: true, in_db, out_db: rms_db(&self.output), spk_score: f32::NAN, who: Who::Unknown };
            return Ok(());
        }

        // 3. Décision sur la trame la plus récente, appliquée à la trame retardée
        let open = self.guard.decide(self.vad_prob, who == Who::Other);
        // file d'échantillons : `lookahead` trames d'avance
        self.delay.extend(self.work.iter().copied());
        for (o, x) in self.output.iter_mut().zip(self.delay.drain(..HOP)) {
            *o = x;
        }
        if who == Who::Other {
            self.decisions.iter_mut().for_each(|d| *d = false); // pas encore joué : on le coupe aussi
        }
        self.decisions.push_back(open);
        let applied = self.decisions.pop_front().unwrap_or(open);
        let gain = self.guard.apply(&mut self.output, applied);
        self.stats = Stats { vad: self.vad_prob, gain, open, in_db, out_db: rms_db(&self.output), spk_score, who };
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
