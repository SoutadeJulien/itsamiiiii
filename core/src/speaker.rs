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
//!
//! Plusieurs voix peuvent être enregistrées ; chacune passe ou est coupée (voir `combine`).

use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, Sender};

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
    GateParams { me, other }
}

pub fn normalize(e: &mut [f32]) {
    let n = e.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    e.iter_mut().for_each(|v| *v /= n);
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Who {
    /// Pas encore assez de voix pour savoir.
    #[default]
    Unknown = 0,
    Me = 1,
    Other = 2,
}

pub struct GateParams {
    /// Score à partir duquel c'est toi.
    pub me: f32,
    /// Score sous lequel c'est quelqu'un d'autre.
    pub other: f32,
}

impl Default for GateParams {
    fn default() -> Self {
        Self { me: 0.38, other: 0.28 }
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

/// Une voix enregistrée, telle que le moteur la reçoit.
pub struct Voice {
    /// Identifiant choisi par l'appli (rendu par `SpeakerGate::heard`).
    pub id: u32,
    /// Empreinte et ses seuils (toi, autre).
    pub print: Option<([f32; EMB], f32, f32)>,
    /// Détecteur affiné et ses seuils (toi, autre) : il décide à la place de l'empreinte.
    /// (`SpeakerGate` prend le détecteur et laisse les seuils.)
    pub tuned: Option<(Option<ToiDetector>, f32, f32)>,
    /// Cette voix passe (sinon elle est coupée).
    pub pass: bool,
}

impl Voice {
    pub fn from_print(id: u32, print: [f32; EMB], me: f32, other: f32) -> Self {
        Self { id, print: Some((print, me, other)), tuned: None, pass: true }
    }

    /// Ajoute le détecteur affiné ; `thr` : ses seuils, sinon ceux d'origine (voir `ToiDetector`).
    pub fn with_tuned(mut self, onnx: &[u8], thr: Option<(f32, f32)>) -> TractResult<Self> {
        let (me, other) = thr.unwrap_or((2.0, -4.65));
        self.tuned = Some((Some(ToiDetector::new(onnx)?), me, other));
        Ok(self)
    }
}

/// Ce qu'on pense d'une voix enregistrée pendant la phrase en cours.
#[derive(Clone, Copy, Debug)]
pub struct Verdict {
    pub who: Who,
    /// Dernier score de ce qui décide pour cette voix (empreinte ou détecteur affiné).
    pub score: f32,
    /// Similarité avec son empreinte (NaN tant qu'elle n'est pas calculée) : seule mesure
    /// comparable d'une voix à l'autre.
    pub cos: f32,
    /// Analyses « pas toi » consécutives alors qu'on la croyait là.
    strikes: u32,
}

impl Verdict {
    const NEW: Self = Self { who: Who::Unknown, score: f32::NAN, cos: f32::NAN, strikes: 0 };

    fn update(&mut self, score: f32, me: f32, other: f32) {
        self.score = score;
        if score >= me {
            self.who = Who::Me;
            self.strikes = 0;
        } else if score < other {
            // déjà reconnue : il faut deux analyses de suite pour changer d'avis
            self.strikes += 1;
            if self.who != Who::Me || self.strikes >= 2 {
                self.who = Who::Other;
            }
        }
    }
}

/// Réunit les verdicts : (laisser passer ou couper, voix reconnue).
/// - Plusieurs voix reconnues à la fois (elles se ressemblent, ou l'une vient de prendre la parole) :
///   la plus proche par l'empreinte l'emporte ; si on ne peut pas comparer, celle qui passe.
/// - Aucune, mais une voix qui passe a été reconnue depuis le début de la phrase (`held`) : elle passe
///   jusqu'au silence. Deux voix mêlées ne ressemblent à aucune des deux, et les détecteurs les
///   rejettent : sans ça, la porte se fermerait dès qu'une seconde voix qui passe prend la parole.
/// - Aucune : avec `strict`, on coupe dès qu'on est sûr que ce n'est aucune des voix qui passent.
/// `voices` : (verdict, passe).
pub fn combine(voices: &[(Verdict, bool)], strict: bool, held: Option<usize>) -> (Who, Option<usize>) {
    let mut best: Option<usize> = None;
    for (i, (v, pass)) in voices.iter().enumerate() {
        if v.who != Who::Me {
            continue;
        }
        let better = best.is_none_or(|b| {
            let (w, wp) = voices[b];
            if v.cos.is_nan() || w.cos.is_nan() { *pass && !wp } else { v.cos > w.cos }
        });
        if better {
            best = Some(i);
        }
    }
    if let Some(i) = best {
        return (if voices[i].1 { Who::Me } else { Who::Other }, best);
    }
    if let Some(h) = held.filter(|&h| voices.get(h).is_some_and(|v| v.1)) {
        return (Who::Me, Some(h));
    }
    let cut = strict && voices.iter().filter(|(_, pass)| *pass).all(|(v, _)| v.who == Who::Other);
    (if cut { Who::Other } else { Who::Unknown }, None)
}

/// Derniers sons et voisement d'une fenêtre d'analyse.
struct Window {
    len: usize,
    min_voiced: f32,
    voiced: VecDeque<bool>, // une valeur par trame de 10 ms
    since: u32,             // trames depuis la dernière analyse
    every_unknown: u32,     // intervalle d'analyse tant que le locuteur est inconnu, puis une fois connu
    every_known: u32,
}

impl Window {
    fn new(len: usize, min_voiced: f32, every_unknown: u32, every_known: u32) -> Self {
        Self { len, min_voiced, voiced: VecDeque::with_capacity(len / 160 + 1), since: 0, every_unknown, every_known }
    }

    fn frame(&mut self, voice: bool) {
        self.voiced.push_back(voice);
        if self.voiced.len() > self.len / 160 {
            self.voiced.pop_front();
        }
        self.since += 1;
    }

    /// Retard sur l'analyse prévue (`None` : rien à analyser maintenant).
    fn due(&self, known: bool, heard: usize) -> Option<u32> {
        let every = if known { self.every_known } else { self.every_unknown };
        let frac = self.voiced.iter().filter(|v| **v).count() as f32 / self.voiced.len().max(1) as f32;
        (self.since >= every && heard >= self.len && frac >= self.min_voiced).then(|| self.since - every)
    }
}

/// Résultat d'une analyse.
enum Score {
    Print([f32; EMB]),
    Toi(f32),
}

/// Les modèles : empreinte générique (analyse 0), puis le détecteur affiné de chaque voix.
struct Scorers {
    /// Calculée une fois pour toutes les voix : inutile quand il n'y en a qu'une et que son détecteur
    /// affiné décide.
    id: Option<SpeakerId>,
    toi: Vec<Option<ToiDetector>>,
}

impl Scorers {
    fn run(&mut self, k: usize, x: &[f32]) -> TractResult<Score> {
        Ok(if k == 0 {
            Score::Print(self.id.as_mut().expect("empreinte").embed(x)?)
        } else {
            Score::Toi(self.toi[k - 1].as_mut().expect("détecteur").score(x)?)
        })
    }
}

/// Où se font les analyses. Une empreinte prend 15 à 40 ms, plus qu'une trame de 10 ms : en direct, elle
/// se calcule dans un autre fil (une à la fois), sinon le son se coupe (mesuré : 43 trous en 25 s).
enum Runner {
    Here(Scorers),
    Thread { jobs: Sender<(usize, Vec<f32>)>, results: Receiver<TractResult<(usize, Score)>>, busy: bool },
}

/// Décide, au fil du son, quelle voix enregistrée on entend, et si elle doit passer.
pub struct SpeakerGate {
    pub voices: Vec<Voice>,
    pub verdicts: Vec<Verdict>,
    /// Coupe aussi les voix qui ne sont pas enregistrées.
    pub strict: bool,
    /// Silence (trames de 10 ms) qui termine une phrase et oublie la décision.
    reset_frames: u32,
    runner: Runner,
    /// Analyses possibles (voir `Scorers`).
    usable: Vec<bool>,
    /// Le silence a terminé la phrase pendant une analyse : son résultat ne compte plus.
    stale: bool,
    /// Fenêtre de l'empreinte, puis une par voix pour les détecteurs affinés (0,3 s).
    windows: Vec<Window>,
    audio: VecDeque<f32>, // dernière seconde à 16 kHz
    silence: u32,         // trames de silence consécutives
    /// Voix qui passe reconnue depuis le début de la phrase (voir `combine`).
    held: Option<usize>,
    /// Identifiant de la voix reconnue (0 : aucune).
    pub heard: u32,
    pub who: Who,
    pub score: f32,
}

impl SpeakerGate {
    /// `live` : analyses dans un autre fil quand elles sont trop longues pour le temps réel.
    pub fn new(mut voices: Vec<Voice>, live: bool) -> TractResult<Self> {
        let need_print = voices.len() > 1 || voices.iter().any(|v| v.tuned.is_none());
        let mut windows = vec![Window::new(WIN, 0.45, 10, 25)];
        windows.extend(voices.iter().map(|_| Window::new(TOI_WIN, 0.6, 5, 20)));
        let toi: Vec<_> = voices.iter_mut().map(|v| v.tuned.as_mut().and_then(|t| t.0.take())).collect();
        let usable = std::iter::once(need_print).chain(toi.iter().map(|t| t.is_some())).collect();
        let mut scorers = Scorers { id: if need_print { Some(SpeakerId::new()?) } else { None }, toi };
        let runner = if live && need_print {
            let (jobs, todo) = channel::<(usize, Vec<f32>)>();
            let (done, results) = channel();
            std::thread::spawn(move || {
                for (k, x) in todo {
                    if done.send(scorers.run(k, &x).map(|s| (k, s))).is_err() {
                        break;
                    }
                }
            });
            Runner::Thread { jobs, results, busy: false }
        } else {
            Runner::Here(scorers)
        };
        Ok(Self {
            verdicts: vec![Verdict::NEW; voices.len()],
            voices,
            strict: true,
            reset_frames: 30,
            runner,
            usable,
            stale: false,
            windows,
            audio: VecDeque::with_capacity(WIN + 512),
            silence: 0,
            held: None,
            heard: 0,
            who: Who::Unknown,
            score: f32::NAN,
        })
    }

    /// Part de voix minimale dans la fenêtre analysée (essais).
    pub fn set_min_voiced(&mut self, v: f32) {
        self.windows.iter_mut().for_each(|w| w.min_voiced = v);
    }

    /// Nouveaux échantillons à 16 kHz.
    pub fn push_audio(&mut self, x: &[f32]) {
        self.audio.extend(x);
        let extra = self.audio.len().saturating_sub(WIN);
        self.audio.drain(..extra);
    }

    /// Une trame de 10 ms : `voice` = la détection de voix y entend une voix.
    pub fn frame(&mut self, voice: bool) -> TractResult<Who> {
        self.windows.iter_mut().for_each(|w| w.frame(voice));
        if voice {
            self.silence = 0;
        } else {
            self.silence = self.silence.saturating_add(1);
            if self.silence >= self.reset_frames {
                // fin de phrase : la suivante peut être celle de quelqu'un d'autre
                self.verdicts.iter_mut().for_each(|v| *v = Verdict { score: v.score, ..Verdict::NEW });
                self.held = None;
                self.stale = true;
            }
        }
        // analyse finie dans l'autre fil
        if let Runner::Thread { results, busy, .. } = &mut self.runner {
            if let Ok(r) = results.try_recv() {
                *busy = false;
                let (k, s) = r?;
                if !self.stale {
                    self.apply(k, s);
                }
            }
        }
        let free = !matches!(self.runner, Runner::Thread { busy: true, .. });
        // tant qu'on ne sait pas qui parle, on analyse souvent (début de phrase : moins de fuite) ;
        // une fois décidé, de temps en temps (un changement de locuteur sans pause, et le calcul).
        // Une seule analyse par trame, la plus en retard : le calcul ne s'empile pas avec le nombre de voix.
        let next = (0..self.windows.len())
            .filter(|&k| free && self.usable[k])
            .filter_map(|k| {
                let known = match k {
                    // chaque voix qu'elle doit départager est décidée et mesurée
                    0 => self.voices.iter().zip(&self.verdicts).all(|(v, d)| if v.tuned.is_some() { !d.cos.is_nan() || v.print.is_none() } else { d.who != Who::Unknown }),
                    _ => self.verdicts[k - 1].who != Who::Unknown,
                };
                self.windows[k].due(known, self.audio.len()).map(|late| (late, k))
            })
            .max_by_key(|&(late, k)| (late, usize::MAX - k));
        if let Some((_, k)) = next {
            self.windows[k].since = 0;
            let n = self.windows[k].len;
            let buf: Vec<f32> = self.audio.range(self.audio.len() - n..).copied().collect();
            self.stale = false;
            match &mut self.runner {
                Runner::Here(m) => {
                    let s = m.run(k, &buf)?;
                    self.apply(k, s);
                }
                Runner::Thread { jobs, busy, .. } => *busy = jobs.send((k, buf)).is_ok(),
            }
        }
        let all: Vec<_> = self.verdicts.iter().copied().zip(self.voices.iter().map(|v| v.pass)).collect();
        let (who, i) = combine(&all, self.strict, self.held);
        if who == Who::Me {
            self.held = i;
        }
        self.who = who;
        self.heard = i.map_or(0, |i| self.voices[i].id);
        self.score = self.verdicts.get(i.unwrap_or(0)).map_or(f32::NAN, |v| v.score);
        Ok(who)
    }

    fn apply(&mut self, k: usize, s: Score) {
        match s {
            Score::Print(e) => {
                for (v, d) in self.voices.iter().zip(&mut self.verdicts) {
                    if let Some((print, me, other)) = &v.print {
                        d.cos = cosine(&e, print);
                        if v.tuned.is_none() {
                            d.update(d.cos, *me, *other);
                        }
                    }
                }
            }
            Score::Toi(x) => {
                if let Some((_, me, other)) = &self.voices[k - 1].tuned {
                    self.verdicts[k - 1].update(x, *me, *other);
                }
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn v(who: Who, cos: f32) -> Verdict {
        Verdict { who, cos, ..Verdict::NEW }
    }

    #[test]
    fn une_voix_coupee_ne_passe_pas() {
        let a = (v(Who::Other, 0.1), true);
        let b = (v(Who::Me, 0.6), false);
        assert_eq!(combine(&[a, b], true, None), (Who::Other, Some(1)));
        assert_eq!(combine(&[a, b], false, None), (Who::Other, Some(1)));
    }

    #[test]
    fn deux_voix_proches_la_plus_ressemblante_gagne() {
        let (pass, cut) = ((v(Who::Me, 0.6), true), (v(Who::Me, 0.4), false));
        assert_eq!(combine(&[cut, pass], true, None), (Who::Me, Some(1)));
        let (pass, cut) = ((v(Who::Me, 0.4), true), (v(Who::Me, 0.6), false));
        assert_eq!(combine(&[pass, cut], true, None), (Who::Other, Some(1)));
        // pas encore comparables : on ne coupe pas
        let (pass, cut) = ((v(Who::Me, f32::NAN), true), (v(Who::Me, f32::NAN), false));
        assert_eq!(combine(&[cut, pass], true, None), (Who::Me, Some(1)));
    }

    #[test]
    fn inconnu_coupe_seulement_si_strict_et_sur() {
        let no = (v(Who::Other, 0.1), true);
        let unsure = (v(Who::Unknown, 0.3), true);
        assert_eq!(combine(&[no, no], true, None), (Who::Other, None));
        assert_eq!(combine(&[no, unsure], true, None), (Who::Unknown, None));
        assert_eq!(combine(&[no, no], false, None), (Who::Unknown, None));
        // aucune voix ne doit passer : tout est coupé
        assert_eq!(combine(&[(v(Who::Unknown, 0.3), false)], true, None), (Who::Other, None));
    }

    #[test]
    fn deux_voix_qui_passent_melangees_restent_ouvertes() {
        // Julien reconnu en début de phrase, puis Marie parle en même temps : les deux détecteurs rejettent le mélange
        let (julien, marie) = ((v(Who::Other, 0.2), true), (v(Who::Other, 0.2), true));
        assert_eq!(combine(&[julien, marie], true, Some(0)), (Who::Me, Some(0)));
        // une voix coupée reconnue l'emporte toujours
        let coupee = (v(Who::Me, 0.6), false);
        assert_eq!(combine(&[julien, coupee], true, Some(0)), (Who::Other, Some(1)));
        // la voix gardée vient d'être marquée coupée : plus de passe-droit
        assert_eq!(combine(&[(v(Who::Other, 0.2), false), marie], true, Some(0)), (Who::Other, None));
    }
}
