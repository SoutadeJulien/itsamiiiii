//! Reconnaissance du locuteur : VoiceGuard ne s'ouvre que pour TA voix.
//!
//! Modèle : CAM++ de WeSpeaker (Apache 2.0), entraîné sur VoxCeleb (plus de 7 000 voix).
//! Il transforme une seconde de voix en une « empreinte » de 512 nombres. Deux empreintes de la
//! même personne pointent dans la même direction : on compare par similarité cosinus (-1..1).
//!
//! Mesuré sur les essais micro de l'utilisateur, empreinte tirée de 80 s de lecture :
//!   tranches de 1 s de sa voix : 1er centile 0,40, médiane 0,58 (même avec un autre micro) ;
//!   26 voix de LibriSpeech (tranches de 1 s) : max 0,35, 99e centile 0,27, médiane 0,09.
//! Sur 0,5 s, les deux se chevauchent : il faut ~1 s de voix pour trancher.
//!
//! Décision (`SpeakerGate`) : toutes les 100 ms tant que le locuteur est inconnu (250 ms ensuite),
//! si la dernière seconde contient au moins 45 % de
//! voix, on calcule son empreinte et sa similarité avec la tienne.
//!   >= `me` (0,38)    : c'est toi ;
//!   <  `other` (0,28) : quelqu'un d'autre, la porte est forcée fermée jusqu'à la fin de sa phrase.
//! La porte s'ouvre toujours vite sur la détection de voix (tes débuts de phrase passent) : la voix
//! d'un autre fuit ~0,45 s avant d'être reconnue et coupée (mesuré sur une conversation de test :
//! 15 % de la voix des autres passe, contre 81 % sans empreinte ; ta voix gardée à 97 % dans les deux cas).
//! Plus bas que 45 %, on commence à couper ta propre voix.

use std::collections::VecDeque;

use tract_onnx::prelude::*;

use crate::fbank::{Fbank, MELS, SR};

const MODEL: &[u8] = include_bytes!("../models/campplus_voxceleb_lm.onnx");
pub const EMB: usize = 512;
/// Fenêtre analysée : 1 s à 16 kHz.
pub const WIN: usize = SR;
const WIN_FRAMES: usize = 1 + (WIN - crate::fbank::FRAME) / crate::fbank::SHIFT; // 98

type Plan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

pub struct SpeakerId {
    plan: Plan,
    fbank: Fbank,
    feats: Vec<f32>,
}

impl SpeakerId {
    pub fn new() -> TractResult<Self> {
        let model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(MODEL))?
            .with_input_fact(0, f32::fact([1, WIN_FRAMES, MELS]).into())?;
        let plan = model.into_optimized()?.into_runnable()?;
        Ok(Self { plan, fbank: Fbank::new(), feats: Vec::with_capacity(WIN_FRAMES * MELS) })
    }

    /// Empreinte normalisée (norme 1) d'exactement 1 s de son à 16 kHz.
    pub fn embed(&mut self, x: &[f32]) -> TractResult<[f32; EMB]> {
        debug_assert_eq!(x.len(), WIN);
        self.fbank.compute_cmn(x, &mut self.feats);
        let input = tract_ndarray::Array3::from_shape_vec((1, WIN_FRAMES, MELS), self.feats.clone())?.into_tensor();
        let out = self.plan.run(tvec!(input.into()))?;
        let v = out[0].to_array_view::<f32>()?;
        let mut e = [0.0f32; EMB];
        for (o, x) in e.iter_mut().zip(v.iter()) {
            *o = *x;
        }
        normalize(&mut e);
        Ok(e)
    }

    /// Empreinte de référence tirée d'un enregistrement de ta voix (16 kHz) : moyenne des empreintes
    /// des tranches de 1 s (pas de 0,5 s) contenant au moins 80 % de voix selon `voiced`
    /// (une valeur 0/1 par bloc de 512 échantillons, comme Silero VAD).
    pub fn enroll(&mut self, x: &[f32], voiced: &[bool]) -> TractResult<Option<([f32; EMB], usize)>> {
        let block = crate::vad::WINDOW;
        let mut acc = [0.0f32; EMB];
        let mut n = 0;
        let mut start = 0;
        while start + WIN <= x.len() {
            let (b0, b1) = (start / block, ((start + WIN) / block).min(voiced.len()));
            let frac = if b1 > b0 { voiced[b0..b1].iter().filter(|v| **v).count() as f32 / (b1 - b0) as f32 } else { 0.0 };
            if frac >= 0.8 {
                let e = self.embed(&x[start..start + WIN])?;
                for (a, v) in acc.iter_mut().zip(e) {
                    *a += v;
                }
                n += 1;
            }
            start += WIN / 2;
        }
        if n == 0 {
            return Ok(None);
        }
        normalize(&mut acc);
        Ok(Some((acc, n)))
    }

    /// Similarités de chaque tranche de 1 s de voix (mêmes règles que `enroll`) avec `print`.
    pub fn slice_scores(&mut self, x: &[f32], voiced: &[bool], print: &[f32; EMB]) -> TractResult<Vec<f32>> {
        let block = crate::vad::WINDOW;
        let mut out = Vec::new();
        let mut start = 0;
        while start + WIN <= x.len() {
            let (b0, b1) = (start / block, ((start + WIN) / block).min(voiced.len()));
            let frac = if b1 > b0 { voiced[b0..b1].iter().filter(|v| **v).count() as f32 / (b1 - b0) as f32 } else { 0.0 };
            if frac >= 0.8 {
                out.push(cosine(&self.embed(&x[start..start + WIN])?, print));
            }
            start += WIN / 2;
        }
        Ok(out)
    }
}

/// Seuils adaptés à une voix, d'après les similarités de ses propres tranches avec son empreinte.
/// On ne monte jamais au-dessus des seuils mesurés sur la voix de référence (0,38 / 0,28) : les autres
/// voix restent sous 0,35 ; pour une voix plus variable, on descend pour ne pas la couper.
pub fn calibrate(own: &[f32]) -> GateParams {
    let mut v = own.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f32| v[((v.len() - 1) as f32 * p) as usize];
    let d = GateParams::default();
    let other = d.other.min(q(0.01) - 0.05).max(0.15);
    let me = d.me.min(q(0.10)).max(other + 0.05);
    GateParams { me, other, ..d }
}

pub fn normalize(e: &mut [f32]) {
    let n = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    e.iter_mut().for_each(|v| *v /= n);
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    /// Pas encore assez de voix pour savoir.
    Unknown = 0,
    Me = 1,
    Other = 2,
}

pub struct GateParams {
    /// Score à partir duquel c'est toi.
    pub me: f32,
    /// Score sous lequel c'est quelqu'un d'autre.
    pub other: f32,
    /// Part de voix minimale dans la fenêtre analysée.
    pub min_voiced: f32,
    /// Silence (trames de 10 ms) qui termine une phrase et oublie la décision.
    pub reset_frames: u32,
    /// Intervalle d'analyse (trames de 10 ms) tant que le locuteur est inconnu, puis une fois connu.
    pub every_unknown: u32,
    pub every_known: u32,
}

impl Default for GateParams {
    fn default() -> Self {
        Self { me: 0.38, other: 0.28, min_voiced: 0.45, reset_frames: 30, every_unknown: 10, every_known: 25 }
    }
}

/// Fenêtre du détecteur entraîné : 0,3 s.
pub const TOI_WIN: usize = SR * 3 / 10;
const TOI_FRAMES: usize = 1 + (TOI_WIN - crate::fbank::FRAME) / crate::fbank::SHIFT; // 28

/// Détecteur « toi / pas toi » entraîné sur ta voix (tools/train_toi) : CAM++ affiné sur des
/// extraits de 0,2 à 0,5 s, ton empreinte intégrée au modèle. Sortie : un logit (> 0 : toi).
/// Mesuré sur des essais tenus à part : en ne coupant qu'1 % de ta voix (seuil -4,65), il reconnaît
/// 78 % des débuts de phrase d'autres voix en 0,3 s (CAM++ d'origine : ~25 %).
/// Conversation de test, avance 100 ms : fuite des autres 0,11-0,28 s par phrase (empreinte : ~0,4 s),
/// ta voix gardée à 97 % comme sans détecteur ; aucune coupure supplémentaire sur tes 9 enregistrements.
/// Seuil « toi » à 2 : un début de phrase ambigu d'un autre ne doit pas être pris pour toi.
pub struct ToiDetector {
    plan: Plan,
    fbank: Fbank,
    feats: Vec<f32>,
}

impl ToiDetector {
    pub fn new(onnx: &[u8]) -> TractResult<Self> {
        let model = tract_onnx::onnx()
            .model_for_read(&mut std::io::Cursor::new(onnx))?
            .with_input_fact(0, f32::fact([1, TOI_FRAMES, MELS]).into())?;
        let plan = model.into_optimized()?.into_runnable()?;
        Ok(Self { plan, fbank: Fbank::new(), feats: Vec::with_capacity(TOI_FRAMES * MELS) })
    }

    pub fn score(&mut self, x: &[f32]) -> TractResult<f32> {
        debug_assert_eq!(x.len(), TOI_WIN);
        self.fbank.compute_cmn(x, &mut self.feats);
        let input = tract_ndarray::Array3::from_shape_vec((1, TOI_FRAMES, MELS), self.feats.clone())?.into_tensor();
        let out = self.plan.run(tvec!(input.into()))?;
        Ok(*out[0].to_array_view::<f32>()?.iter().next().unwrap())
    }
}

enum Scorer {
    /// Empreinte générique (1 s) comparée à la tienne.
    Print(SpeakerId, [f32; EMB]),
    /// Détecteur entraîné (0,3 s).
    Toi(ToiDetector),
}

/// Décide, au fil du son, si la voix entendue est la tienne.
pub struct SpeakerGate {
    pub params: GateParams,
    scorer: Scorer,
    win: usize,
    audio: VecDeque<f32>,   // dernière fenêtre à 16 kHz
    voiced: VecDeque<bool>, // une valeur par trame de 10 ms, sur la dernière fenêtre
    since: u32,             // trames depuis la dernière analyse
    silence: u32,           // trames de silence consécutives
    strikes: u32,           // analyses « pas toi » consécutives alors qu'on te croyait là
    pub who: Who,
    pub score: f32,
}

impl SpeakerGate {
    /// Avec ton empreinte générique (fenêtre 1 s).
    pub fn new(target: [f32; EMB]) -> TractResult<Self> {
        Ok(Self::with(Scorer::Print(SpeakerId::new()?, target), WIN, GateParams::default()))
    }

    /// Avec ton empreinte générique et des seuils choisis (voir `calibrate`).
    pub fn with_params(target: [f32; EMB], params: GateParams) -> TractResult<Self> {
        Ok(Self::with(Scorer::Print(SpeakerId::new()?, target), WIN, params))
    }

    /// Avec le détecteur entraîné sur ta voix (fenêtre 0,3 s).
    pub fn new_toi(onnx: &[u8]) -> TractResult<Self> {
        let params = GateParams { me: 2.0, other: -4.65, min_voiced: 0.6, reset_frames: 30, every_unknown: 5, every_known: 20 };
        Ok(Self::with(Scorer::Toi(ToiDetector::new(onnx)?), TOI_WIN, params))
    }

    fn with(scorer: Scorer, win: usize, params: GateParams) -> Self {
        Self {
            params,
            scorer,
            win,
            audio: VecDeque::with_capacity(win + 512),
            voiced: VecDeque::with_capacity(win / 160 + 1),
            since: 0,
            silence: 0,
            strikes: 0,
            who: Who::Unknown,
            score: f32::NAN,
        }
    }

    /// Nouveaux échantillons à 16 kHz.
    pub fn push_audio(&mut self, x: &[f32]) {
        self.audio.extend(x);
        while self.audio.len() > self.win {
            self.audio.pop_front();
        }
    }

    /// Une trame de 10 ms : `voice` = la détection de voix y entend une voix.
    pub fn frame(&mut self, voice: bool) -> TractResult<Who> {
        self.voiced.push_back(voice);
        if self.voiced.len() > self.win / 160 {
            self.voiced.pop_front();
        }
        if voice {
            self.silence = 0;
        } else {
            self.silence = self.silence.saturating_add(1);
            if self.silence >= self.params.reset_frames {
                self.who = Who::Unknown; // fin de phrase : la suivante peut être celle de quelqu'un d'autre
                self.strikes = 0;
            }
        }
        self.since += 1;
        // tant qu'on ne sait pas qui parle, on analyse souvent (début de phrase : moins de fuite) ;
        // une fois décidé, de temps en temps (un changement de locuteur sans pause, et le calcul)
        let every = if self.who == Who::Unknown { self.params.every_unknown } else { self.params.every_known };
        if self.since >= every && self.audio.len() >= self.win {
            let frac = self.voiced.iter().filter(|v| **v).count() as f32 / self.voiced.len().max(1) as f32;
            if frac >= self.params.min_voiced {
                self.since = 0;
                let (a, b) = self.audio.as_slices();
                let mut buf = Vec::with_capacity(self.win);
                buf.extend_from_slice(a);
                buf.extend_from_slice(b);
                self.score = match &mut self.scorer {
                    Scorer::Print(id, target) => cosine(&id.embed(&buf)?, target),
                    Scorer::Toi(d) => d.score(&buf)?,
                };
                if self.score >= self.params.me {
                    self.who = Who::Me;
                    self.strikes = 0;
                } else if self.score < self.params.other {
                    // déjà reconnu comme toi : il faut deux analyses de suite pour changer d'avis
                    self.strikes += 1;
                    if self.who != Who::Me || self.strikes >= 2 {
                        self.who = Who::Other;
                    }
                }
            }
        }
        Ok(self.who)
    }
}

/// Lit une empreinte enregistrée (512 f32, petit-boutiste).
pub fn read_print(bytes: &[u8]) -> Option<[f32; EMB]> {
    if bytes.len() != EMB * 4 {
        return None;
    }
    let mut e = [0.0f32; EMB];
    for (i, c) in bytes.chunks_exact(4).enumerate() {
        e[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
    Some(e)
}

pub fn write_print(e: &[f32; EMB]) -> Vec<u8> {
    e.iter().flat_map(|v| v.to_le_bytes()).collect()
}
