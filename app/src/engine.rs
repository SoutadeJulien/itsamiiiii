//! Moteur temps réel : micro + ce qui part vers les enceintes (WASAPI) -> anti-écho -> filtre de voix
//! -> câble virtuel. Le micro donne la cadence ; les deux autres flux passent par de petites réserves.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use nc_core::room::Learner;
use nc_core::{Param, Processor};
use wasapi::*;

use crate::echo::{EchoKiller, Residual, HOP};
use crate::settings::Settings;

const SR: usize = 48000;
/// Réserves : on recommence à lire après une panne quand il y a ce minimum…
const REFILL: usize = 2 * HOP;
/// … et on jette l'excédent au-delà de ce maximum (latence bornée).
const MAX_BUF: usize = 10 * HOP;
/// Avance gardée dans l'appareil de sortie.
const DEVICE_AHEAD: usize = 3 * HOP;
/// Réserve visée entre le traitement et la sortie.
const OUT_RESERVE: usize = 4 * HOP;

#[derive(Default)]
pub struct AtomicF32(AtomicU32);
impl AtomicF32 {
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Relaxed))
    }
    pub fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Relaxed)
    }
}

/// Partagé entre le panneau et le moteur : interrupteurs modifiables en direct, et mesures.
#[derive(Default)]
pub struct Shared {
    pub enabled: AtomicBool,
    pub muted: AtomicBool,
    /// Volume ajouté à la sortie (facteur).
    pub volume: AtomicF32,
    pub echo: AtomicBool,
    pub echo_network: AtomicBool,
    pub voice_gate: AtomicBool,
    pub only_me: AtomicBool,
    pub threshold: AtomicF32,
    pub attack_ms: AtomicF32,
    pub release_ms: AtomicF32,
    pub room: AtomicBool,
    pub room_db: AtomicF32,
    /// Enregistrement de la pièce vide : trames de 10 ms restantes (0 = pas en cours).
    pub room_left: AtomicU32,
    /// Un profil de la pièce existe pour ce micro.
    pub room_ready: AtomicBool,
    /// Pourquoi l'enregistrement de la pièce a échoué (vide sinon).
    pub room_msg: Mutex<String>,
    stop: AtomicBool,
    pub running: AtomicBool,
    pub mic_db: AtomicF32,
    pub speakers_db: AtomicF32,
    pub out_db: AtomicF32,
    pub gate_open: AtomicBool,
    /// 0 : inconnu, 1 : toi, 2 : quelqu'un d'autre
    pub who: AtomicU32,
    pub echo_delay_ms: AtomicF32,
    pub cpu: AtomicF32,
    pub latency_ms: AtomicF32,
    pub dropouts: AtomicU32,
    pub mic_count: std::sync::atomic::AtomicU64,
    pub out_count: std::sync::atomic::AtomicU64,
    /// Inscription en cours : le son brut du micro s'y ajoute.
    pub recording: Mutex<Option<Vec<f32>>>,
    /// Ce qui reconnaît ta voix : 0 rien, 1 empreinte, 2 détecteur affiné.
    pub voice_kind: AtomicU32,
    pub status: Mutex<String>,
    pub names: Mutex<[String; 3]>,
    /// Écoute du micro : LISTEN_OFF, LISTEN_RAW ou LISTEN_PROCESSED.
    pub listen: AtomicU32,
    /// Pourquoi l'écoute s'est arrêtée toute seule (vide sinon).
    pub listen_msg: Mutex<String>,
    /// Signaux pour les graphes, remplis seulement pendant l'écoute.
    pub scope: Mutex<Scope>,
}

pub const LISTEN_OFF: u32 = 0;
pub const LISTEN_RAW: u32 = 1;
pub const LISTEN_PROCESSED: u32 = 2;

/// Trames (10 ms) d'historique des graphes, et échantillons gardés pour le spectre.
pub const SCOPE_HOPS: usize = 500;
pub const SCOPE_FFT: usize = 4096;

/// Micro brut et sortie traitée, recalés l'un sur l'autre.
#[derive(Default)]
pub struct Scope {
    /// Crête de chaque trame : [brut, traité].
    pub peaks: VecDeque<[f32; 2]>,
    /// Derniers échantillons : [brut, traité].
    pub tail: [VecDeque<f32>; 2],
}

impl Scope {
    fn push(&mut self, raw: &[f32], processed: &[f32]) {
        let peak = |x: &[f32]| x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        self.peaks.push_back([peak(raw), peak(processed)]);
        if self.peaks.len() > SCOPE_HOPS {
            self.peaks.pop_front();
        }
        for (t, x) in self.tail.iter_mut().zip([raw, processed]) {
            t.extend(x);
            let extra = t.len().saturating_sub(SCOPE_FFT);
            t.drain(..extra);
        }
    }
}

impl Shared {
    pub fn apply(&self, s: &Settings) {
        self.enabled.store(s.enabled, Relaxed);
        self.muted.store(s.muted, Relaxed);
        self.volume.set(10f32.powf(s.volume_db as f32 / 20.0));
        self.echo.store(s.echo, Relaxed);
        self.echo_network.store(s.echo_network, Relaxed);
        self.voice_gate.store(s.voice_gate, Relaxed);
        self.only_me.store(s.only_me, Relaxed);
        self.threshold.set(s.voice_threshold());
        self.attack_ms.set(s.attack_ms as f32);
        self.release_ms.set(s.release_ms as f32);
        self.room.store(s.room, Relaxed);
        self.room_db.set(s.room_db as f32);
    }
    /// Démarre, change ou arrête l'écoute du micro.
    pub fn set_listen(&self, mode: u32) {
        if self.listen.swap(mode, Relaxed) == LISTEN_OFF && mode != LISTEN_OFF {
            *self.scope.lock().unwrap() = Scope::default();
            self.listen_msg.lock().unwrap().clear();
        }
    }
    fn stop_listen(&self, msg: String) {
        self.listen.store(LISTEN_OFF, Relaxed);
        *self.listen_msg.lock().unwrap() = msg;
    }
    fn fail(&self, msg: String) {
        *self.status.lock().unwrap() = msg;
        self.stop.store(true, Relaxed);
    }
}

pub struct Engine {
    pub shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

/// (identifiant, nom) des périphériques actifs.
pub fn list_devices(dir: Direction) -> Vec<(String, String)> {
    let _ = initialize_mta();
    let mut v = Vec::new();
    if let Ok(c) = DeviceCollection::new(&dir) {
        for i in 0..c.get_nbr_devices().unwrap_or(0) {
            if let Ok(d) = c.get_device_at_index(i) {
                if let (Ok(id), Ok(n)) = (d.get_id(), d.get_friendlyname()) {
                    v.push((id, n));
                }
            }
        }
    }
    v
}

fn find(dir: Direction, id: &str) -> Result<Device, String> {
    if !id.is_empty() {
        let c = DeviceCollection::new(&dir).map_err(|e| e.to_string())?;
        for i in 0..c.get_nbr_devices().unwrap_or(0) {
            let d = c.get_device_at_index(i).map_err(|e| e.to_string())?;
            if d.get_id().ok().as_deref() == Some(id) {
                return Ok(d);
            }
        }
    }
    get_default_device(&dir).map_err(|e| e.to_string())
}

/// Sortie : celle choisie, sinon le premier « CABLE Input » (VB-Audio Virtual Cable).
fn find_output(id: &str) -> Result<Device, String> {
    let c = DeviceCollection::new(&Direction::Render).map_err(|e| e.to_string())?;
    let mut cable = None;
    for i in 0..c.get_nbr_devices().unwrap_or(0) {
        let d = c.get_device_at_index(i).map_err(|e| e.to_string())?;
        if !id.is_empty() && d.get_id().ok().as_deref() == Some(id) {
            return Ok(d);
        }
        if cable.is_none() && d.get_friendlyname().unwrap_or_default().to_lowercase().contains("cable input") {
            cable = Some(d);
        }
    }
    cable.ok_or_else(|| {
        crate::i18n::t(
            "Virtual cable not found: install VB-Audio Virtual Cable (vb-audio.com), then restart the app.",
            "Câble virtuel introuvable : installe VB-Audio Virtual Cable (vb-audio.com), puis redémarre l'appli.",
        )
        .into()
    })
}

struct Stream {
    client: AudioClient,
    event: Handle,
    channels: usize,
}

/// Ouvre un flux 48 kHz float (Windows convertit si besoin). `capture_from_render` : capture « loopback ».
fn open(dev: &Device, capture: bool) -> Result<Stream, String> {
    let e = |e: WasapiError| e.to_string();
    let mut client = dev.get_iaudioclient().map_err(e)?;
    let mix = client.get_mixformat().map_err(e)?;
    let channels = mix.get_nchannels() as usize;
    let fmt = WaveFormat::new(32, 32, &SampleType::Float, SR, channels, None);
    // capture : 100 ms de marge (le traitement d'une trame peut prendre plus de 10 ms par à-coups)
    let hns = if capture { 1_000_000 } else { 800_000 };
    let mode = StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: hns };
    let dir = if capture { Direction::Capture } else { Direction::Render };
    client.initialize_client(&fmt, &dir, &mode).map_err(e)?;
    let event = client.set_get_eventhandle().map_err(e)?;
    Ok(Stream { client, event, channels })
}

fn db(x: &[f32]) -> f32 {
    10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).max(1e-10).log10()
}

/// Réserve partagée entre deux fils, avec reprise après panne.
#[derive(Default)]
struct Fifo {
    q: VecDeque<f32>,
    starved: bool,
}

impl Fifo {
    fn push(&mut self, x: impl IntoIterator<Item = f32>) {
        self.q.extend(x);
        if self.q.len() > MAX_BUF {
            let n = self.q.len() - REFILL;
            self.q.drain(..n);
        }
    }
}

/// Lit une réserve à une cadence très légèrement ajustée (±0,5 %, interpolation linéaire) pour que
/// son niveau reste près de `target` : absorbe l'écart d'horloge entre deux appareils sans trou.
struct DriftReader {
    pos: f64,
    level: f64,
    target: f64,
}

impl DriftReader {
    fn new(target: usize) -> Self {
        Self { pos: 0.0, level: target as f64, target: target as f64 }
    }

    /// Renvoie le nombre d'échantillons écrits dans `out` (0 si la réserve est en reconstitution).
    fn read(&mut self, f: &mut Fifo, out: &mut [f32]) -> usize {
        if f.starved {
            if (f.q.len() as f64) < self.target {
                return 0;
            }
            f.starved = false;
            self.level = f.q.len() as f64;
            self.pos = 0.0;
        }
        self.level = 0.995 * self.level + 0.005 * f.q.len() as f64;
        let ratio = 1.0 + 0.005 * ((self.level - self.target) / self.target).clamp(-1.0, 1.0);
        let mut n = 0;
        for o in out.iter_mut() {
            let i = self.pos as usize;
            if i + 1 >= f.q.len() {
                f.starved = true;
                break;
            }
            let t = (self.pos - i as f64) as f32;
            *o = f.q[i] * (1.0 - t) + f.q[i + 1] * t;
            self.pos += ratio;
            n += 1;
        }
        let used = (self.pos as usize).min(f.q.len());
        f.q.drain(..used);
        self.pos -= used as f64;
        n
    }
}

/// Alimente l'écoute et les graphes, trame par trame, depuis le fil du micro.
#[derive(Default)]
struct Monitor {
    /// Micro brut en attente, pour l'afficher en face de la sortie traitée (qui arrive plus tard).
    delay: VecDeque<Vec<f32>>,
    /// Trames très fortes accumulées : signe d'un effet Larsen.
    hot: u32,
}

impl Monitor {
    const HOT_DB: f32 = -12.0;
    const HOT_HOPS: u32 = 100;

    fn tick(&mut self, sh: &Shared, q: &Mutex<Fifo>, raw: &[f32], processed: &[f32], latency_ms: f32) {
        let mode = sh.listen.load(Relaxed);
        if mode == LISTEN_OFF {
            self.delay.clear();
            self.hot = 0;
            return;
        }
        let heard = if mode == LISTEN_RAW { raw } else { processed };
        q.lock().unwrap().push(heard.iter().copied());
        self.hot = if db(heard) > Self::HOT_DB { self.hot + 1 } else { self.hot.saturating_sub(2) };
        if self.hot > Self::HOT_HOPS {
            sh.stop_listen(
                crate::i18n::t(
                    "Stopped: the sound was looping between your speakers and your microphone. Use headphones.",
                    "Arrêté : le son tournait en boucle entre tes enceintes et ton micro. Mets un casque.",
                )
                .into(),
            );
            return;
        }
        self.delay.push_back(raw.to_vec());
        let keep = (latency_ms / 10.0).round() as usize + 1;
        if self.delay.len() >= keep {
            let extra = self.delay.len() - keep;
            self.delay.drain(..extra);
            let aligned = self.delay.pop_front().unwrap();
            sh.scope.lock().unwrap().push(&aligned, processed);
        }
    }
}

/// Limiteur de crête : jamais au-dessus de -1 dBFS. Il regarde 1,5 ms en avance et baisse le gain en
/// pente douce : un fort volume de sortie ne fait pas craquer la voix.
struct Limiter {
    /// Échantillons en attente, gain qu'il faudrait à chacun, et gains tenus sur la même durée.
    wait: VecDeque<f32>,
    need: VecDeque<f32>,
    held: VecDeque<f32>,
    gain: f32,
}

impl Default for Limiter {
    fn default() -> Self {
        let full = |v: f32| VecDeque::from(vec![v; Self::AHEAD]);
        Self { wait: full(0.0), need: full(1.0), held: full(1.0), gain: 1.0 }
    }
}

impl Limiter {
    const CEIL: f32 = 0.89;
    const AHEAD: usize = 72;
    /// Remontée du gain : ~100 ms.
    const RELEASE: f32 = 1.0 / 4800.0;

    fn process(&mut self, x: &mut [f32]) {
        fn slide(q: &mut VecDeque<f32>, v: f32) {
            q.pop_front();
            q.push_back(v);
        }
        for v in x {
            slide(&mut self.wait, *v);
            slide(&mut self.need, (Self::CEIL / v.abs().max(1e-9)).min(1.0));
            let min = self.need.iter().copied().fold(1.0, f32::min);
            self.gain = if min < self.gain { min } else { self.gain + (min - self.gain) * Self::RELEASE };
            slide(&mut self.held, self.gain);
            *v = self.wait[0] * self.held.iter().sum::<f32>() / Self::AHEAD as f32;
        }
    }
}

/// Gain qui rejoint sa nouvelle valeur en une trame, sans clic.
struct Ramp(f32);

impl Ramp {
    fn process(&mut self, x: &mut [f32], target: f32) {
        let (start, n) = (self.0, x.len() as f32);
        for (i, v) in x.iter_mut().enumerate() {
            *v *= start + (target - start) * (i + 1) as f32 / n;
        }
        self.0 = target;
    }
}

impl Engine {
    pub fn start(s: &Settings, shared: Arc<Shared>) -> Self {
        shared.stop.store(false, Relaxed);
        shared.running.store(true, Relaxed);
        shared.apply(s);
        shared.room_left.store(0, Relaxed);
        shared.room_ready.store(false, Relaxed);
        *shared.status.lock().unwrap() = crate::i18n::t("Starting…", "Démarrage…").into();
        for m in [&shared.mic_db, &shared.speakers_db, &shared.out_db] {
            m.set(-100.0);
        }
        let spk = Arc::new(Mutex::new(Fifo { starved: true, ..Default::default() }));
        let out = Arc::new(Mutex::new(Fifo { starved: true, ..Default::default() }));
        let mon = Arc::new(Mutex::new(Fifo { starved: true, ..Default::default() }));
        let mut threads = Vec::new();
        let (sh, q, id, out_id) = (shared.clone(), mon.clone(), s.monitor.clone(), s.output.clone());
        threads.push(std::thread::spawn(move || monitor(&sh, &q, &id, &out_id)));
        let (sh, q, id, mon_id) = (shared.clone(), spk.clone(), s.speakers.clone(), s.monitor.clone());
        threads.push(std::thread::spawn(move || {
            if let Err(e) = loopback(&sh, &q, &id, &mon_id) {
                sh.fail(format!("{} : {e}", crate::i18n::t("Speakers", "Enceintes")));
            }
        }));
        let (sh, q, id) = (shared.clone(), out.clone(), s.output.clone());
        threads.push(std::thread::spawn(move || {
            if let Err(e) = render(&sh, &q, &id) {
                sh.fail(e);
            }
        }));
        let (sh, st) = (shared.clone(), s.clone());
        threads.push(std::thread::spawn(move || {
            if let Err(e) = capture(&sh, &st, &spk, &out, &mon) {
                sh.fail(format!("{} : {e}", crate::i18n::t("Microphone", "Micro")));
            }
        }));
        Self { shared, threads }
    }

    pub fn stop(self) {
        self.shared.stop.store(true, Relaxed);
        for t in self.threads {
            let _ = t.join();
        }
        self.shared.running.store(false, Relaxed);
    }

    pub fn alive(&self) -> bool {
        !self.shared.stop.load(Relaxed)
    }
}

/// Tout ce que joue l'ordinateur, sauf nous (Windows 10 2004 et suivants).
fn open_without_us() -> Result<Stream, String> {
    let e = |e: WasapiError| e.to_string();
    let channels = 2;
    let mut client = AudioClient::new_application_loopback_client(std::process::id(), false).map_err(e)?;
    let fmt = WaveFormat::new(32, 32, &SampleType::Float, SR, channels, None);
    let mode = StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: 1_000_000 };
    client.initialize_client(&fmt, &Direction::Capture, &mode).map_err(e)?;
    let event = client.set_get_eventhandle().map_err(e)?;
    Ok(Stream { client, event, channels })
}

/// Capte ce qui part vers les enceintes (référence de l'anti-écho). Pendant une écoute sur ces mêmes
/// enceintes, on s'en retire : sinon ta voix, rejouée en retard, passerait pour de l'écho et serait
/// affaiblie de 2 à 3 dB (mesuré), y compris dans Discord.
fn loopback(sh: &Shared, q: &Mutex<Fifo>, id: &str, mon_id: &str) -> Result<(), String> {
    initialize_mta().ok().map_err(|e| e.to_string())?;
    let dev = find(Direction::Render, id)?;
    sh.names.lock().unwrap()[1] = dev.get_friendlyname().unwrap_or_default();
    while !sh.stop.load(Relaxed) {
        let listening = sh.listen.load(Relaxed) != LISTEN_OFF;
        let same = listening && find(Direction::Render, mon_id).is_ok_and(|m| m.get_id().ok() == dev.get_id().ok());
        let st = match same.then(open_without_us) {
            Some(Ok(st)) => st,
            _ => open(&dev, true)?,
        };
        pump(sh, q, &st, &|| !sh.stop.load(Relaxed) && (sh.listen.load(Relaxed) != LISTEN_OFF) == listening)?;
    }
    Ok(())
}

fn pump(sh: &Shared, q: &Mutex<Fifo>, st: &Stream, go: &dyn Fn() -> bool) -> Result<(), String> {
    let cc = st.client.get_audiocaptureclient().map_err(|e| e.to_string())?;
    st.client.start_stream().map_err(|e| e.to_string())?;
    let bpf = 4 * st.channels;
    let mut raw = vec![0u8; bpf * SR];
    let mut lvl = Vec::new();
    while go() {
        if st.event.wait_for_event(100).is_err() {
            sh.speakers_db.set(-100.0);
            continue;
        }
        while let Some(p) = cc.get_next_packet_size().map_err(|e| e.to_string())? {
            if p == 0 {
                break;
            }
            let (got, _) = cc.read_from_device(&mut raw[..p as usize * bpf]).map_err(|e| e.to_string())?;
            let mono = raw[..got as usize * bpf].chunks(bpf).map(|f| {
                f.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).sum::<f32>() / st.channels as f32
            });
            lvl.clear();
            lvl.extend(mono);
            sh.speakers_db.set(db(&lvl));
            q.lock().unwrap().push(lvl.iter().copied());
        }
    }
    st.client.stop_stream().ok();
    Ok(())
}

fn render(sh: &Shared, q: &Mutex<Fifo>, id: &str) -> Result<(), String> {
    initialize_mta().ok().map_err(|e| e.to_string())?;
    let dev = find_output(id)?;
    sh.names.lock().unwrap()[2] = dev.get_friendlyname().unwrap_or_default();
    let st = open(&dev, false).map_err(|e| format!("{} : {e}", crate::i18n::t("Output", "Sortie")))?;
    play(sh, q, &st, &|| !sh.stop.load(Relaxed), true)
}

/// Écoute du micro : ouvre le casque (ou la sortie choisie) seulement quand on la demande. Une panne
/// ici arrête l'écoute, jamais le micro virtuel.
fn monitor(sh: &Shared, q: &Mutex<Fifo>, id: &str, out_id: &str) {
    let _ = initialize_mta();
    while !sh.stop.load(Relaxed) {
        if sh.listen.load(Relaxed) == LISTEN_OFF {
            std::thread::sleep(std::time::Duration::from_millis(30));
            continue;
        }
        let r = find(Direction::Render, id).and_then(|dev| {
            if find_output(out_id).is_ok_and(|o| o.get_id().ok() == dev.get_id().ok()) {
                return Err(crate::i18n::t(
                    "Pick your headphones below: this output is the virtual cable.",
                    "Choisis ton casque ci-dessous : cette sortie est le câble virtuel.",
                )
                .into());
            }
            let st = open(&dev, false)?;
            *q.lock().unwrap() = Fifo { starved: true, ..Default::default() };
            play(sh, q, &st, &|| !sh.stop.load(Relaxed) && sh.listen.load(Relaxed) != LISTEN_OFF, false)
        });
        if let Err(e) = r {
            sh.stop_listen(e);
        }
    }
}

/// Joue une réserve sur un appareil tant que `go` le dit. `main` : c'est la sortie du micro virtuel,
/// on compte ses échantillons et ses coupures.
fn play(sh: &Shared, q: &Mutex<Fifo>, st: &Stream, go: &dyn Fn() -> bool, main: bool) -> Result<(), String> {
    let rc = st.client.get_audiorenderclient().map_err(|e| e.to_string())?;
    let mut mono = vec![0f32; SR];
    let mut raw = vec![0u8; 4 * st.channels * SR];
    let total = st.client.get_buffer_size().map_err(|e| e.to_string())? as usize;
    let mut started = false;
    // essai : NC_MUTE=1 n'envoie que du silence au câble virtuel
    let mute = main && std::env::var("NC_MUTE").is_ok();
    // réserve de 40 ms : le traitement d'une trame prend parfois plus de 10 ms
    let mut reader = DriftReader::new(OUT_RESERVE);
    st.client.start_stream().map_err(|e| e.to_string())?;
    while go() {
        if st.event.wait_for_event(100).is_err() {
            continue;
        }
        let free = st.client.get_available_space_in_frames().map_err(|e| e.to_string())? as usize;
        let queued = total - free;
        // on garde ~30 ms d'avance dans l'appareil : le câble virtuel lit par gros paquets et
        // insère du silence (grésillement) s'il en manque ; le reste attend dans la réserve
        let want = free.min(DEVICE_AHEAD.saturating_sub(queued));
        let mut n = reader.read(&mut q.lock().unwrap(), &mut mono[..want]);
        if n > 0 {
            started = true;
        }
        if queued + n < HOP {
            let pad = (HOP - queued - n).min(free - n);
            mono[n..n + pad].fill(0.0);
            n += pad;
            if started && main {
                sh.dropouts.fetch_add(1, Relaxed);
            }
        }
        if n == 0 {
            continue;
        }
        let bytes = &mut raw[..n * 4 * st.channels];
        if mute {
            mono[..n].fill(0.0);
        }
        for (f, x) in bytes.chunks_mut(4 * st.channels).zip(&mono[..n]) {
            for c in f.chunks_mut(4) {
                c.copy_from_slice(&x.to_le_bytes());
            }
        }
        rc.write_to_device(n, bytes, None).map_err(|e| e.to_string())?;
        if main {
            sh.out_count.fetch_add(n as u64, Relaxed);
        }
    }
    st.client.stop_stream().ok();
    Ok(())
}

fn capture(sh: &Shared, s: &Settings, spk: &Mutex<Fifo>, out: &Mutex<Fifo>, mon: &Mutex<Fifo>) -> Result<(), String> {
    initialize_mta().ok().map_err(|e| e.to_string())?;
    // modèles : chargés avant d'ouvrir le micro
    let lookahead = (s.lookahead_ms as usize / 10).clamp(3, 50);
    let mut proc = Processor::new(lookahead)?;
    let kind = match crate::profile::load() {
        crate::profile::Voice::Tuned(onnx, thr) => {
            match thr {
                Some((me, other)) => proc.set_toi_model_with(&onnx, me, other)?,
                None => proc.set_toi_model(&onnx)?,
            }
            2
        }
        crate::profile::Voice::Print(p) => {
            let mut e = [0.0f32; nc_core::speaker::EMB];
            e.copy_from_slice(&p.print);
            proc.set_voice_profile(e, p.me, p.other)?;
            1
        }
        crate::profile::Voice::None => 0,
    };
    sh.voice_kind.store(kind, Relaxed);
    let res = Residual::new(crate::RES_ONNX, crate::RES_BANDS).map_err(|e| e.to_string())?;
    let mut ek = EchoKiller::new(1000.0, Some(res), s.echo_delay_ms);
    let dev = find(Direction::Capture, &s.mic)?;
    sh.names.lock().unwrap()[0] = dev.get_friendlyname().unwrap_or_default();
    let st = open(&dev, true)?;
    let ch = s.mic_channel.min(st.channels - 1);
    let cc = st.client.get_audiocaptureclient().map_err(|e| e.to_string())?;
    let bpf = 4 * st.channels;
    let mut raw = vec![0u8; bpf * SR];
    let mut mic: Vec<f32> = Vec::with_capacity(SR);
    let (mut x, mut r, mut e) = (vec![0f32; HOP], vec![0f32; HOP], vec![0f32; HOP]);
    let mut busy = 0.0f32;
    let mut spk_reader = DriftReader::new(3 * HOP);
    let mut limiter = Limiter::default();
    let mut volume = Ramp(sh.volume.get());
    let mut mute = Ramp(0.0);
    // bruit de la pièce : profil chargé, celui que le filtre utilise (0 aucun, 1 brut, 2 après anti-écho), apprentissage
    let mic_id = dev.get_id().unwrap_or_default();
    let mut room = crate::profile::load_room(&mic_id, ch);
    sh.room_ready.store(room.is_some(), Relaxed);
    let mut room_used = 0;
    let mut learn: Option<[Learner; 2]> = None;
    let mut monitor = Monitor::default();
    // essai : NC_TAP=dossier enregistre micro / référence / sortie
    let tap = std::env::var("NC_TAP").ok();
    let mut taps: [Vec<f32>; 3] = Default::default();
    // essai : NC_FILE=fichier.wav remplace le son du micro (au rythme du vrai micro)
    let file: Option<Vec<f32>> = std::env::var("NC_FILE").ok().map(|p| {
        let mut r = hound::WavReader::open(&p).expect("NC_FILE");
        let c = r.spec().channels as usize;
        r.samples::<f32>().map(|x| x.unwrap()).collect::<Vec<_>>().chunks(c).map(|f| f[0]).collect()
    });
    let mut file_pos = 0;
    st.client.start_stream().map_err(|e| e.to_string())?;
    // la sortie a pu échouer pendant le chargement : on n'efface pas son message
    if !sh.stop.load(Relaxed) {
        sh.status.lock().unwrap().clear();
    }
    while !sh.stop.load(Relaxed) {
        if st.event.wait_for_event(200).is_err() {
            continue;
        }
        while let Some(p) = cc.get_next_packet_size().map_err(|e| e.to_string())? {
            if p == 0 {
                break;
            }
            let (got, _) = cc.read_from_device(&mut raw[..p as usize * bpf]).map_err(|e| e.to_string())?;
            sh.mic_count.fetch_add(got as u64, Relaxed);
            mic.extend(raw[..got as usize * bpf].chunks(bpf).map(|f| {
                let k = ch * 4;
                f32::from_le_bytes([f[k], f[k + 1], f[k + 2], f[k + 3]])
            }));
            if let Some(fv) = &file {
                let n = mic.len() - got as usize;
                for v in &mut mic[n..] {
                    *v = fv.get(file_pos).copied().unwrap_or(0.0);
                    file_pos += 1;
                }
            }
        }
        while mic.len() >= HOP {
            let t0 = Instant::now();
            x.copy_from_slice(&mic[..HOP]);
            if let Some(r) = sh.recording.lock().unwrap().as_mut() {
                r.extend_from_slice(&x);
            }
            mic.drain(..HOP);
            let got = spk_reader.read(&mut spk.lock().unwrap(), &mut r);
            r[got..].fill(0.0);
            sh.mic_db.set(db(&x));
            let echo = sh.echo.load(Relaxed);
            let left = sh.room_left.load(Relaxed);
            let enabled = sh.enabled.load(Relaxed);
            if (enabled && echo) || left > 0 {
                ek.residual_enabled = sh.echo_network.load(Relaxed);
                ek.process(&x, &r, &mut e);
            }
            if left > 0 {
                let l = learn.get_or_insert_with(Default::default);
                l[0].push(&x);
                l[1].push(&e);
                if left == 1 {
                    let [a, b] = learn.take().unwrap();
                    let msg = match (a.finish(), b.finish()) {
                        (Some(raw), Some(echo)) => {
                            let p = crate::profile::Room { mic: mic_id.clone(), channel: ch, raw, echo };
                            let saved = crate::profile::save_room(&p);
                            room = Some(p);
                            room_used = 0;
                            sh.room_ready.store(true, Relaxed);
                            saved.err().unwrap_or_default()
                        }
                        _ => crate::i18n::t("Recording too short.", "Enregistrement trop court.").into(),
                    };
                    *sh.room_msg.lock().unwrap() = msg;
                }
                // une annulation (0) entre-temps n'est pas écrasée
                let _ = sh.room_left.compare_exchange(left, left - 1, Relaxed, Relaxed);
            } else {
                learn = None;
            }
            let heard = if sh.muted.load(Relaxed) { 0.0 } else { 1.0 };
            if !enabled {
                e.copy_from_slice(&x);
                mute.process(&mut e, heard);
                out.lock().unwrap().push(e.iter().copied());
                monitor.tick(sh, mon, &x, &e, 0.0);
                sh.out_db.set(db(&e));
                sh.gate_open.store(true, Relaxed);
                continue;
            }
            if echo {
                sh.echo_delay_ms.set(ek.delay_ms as f32);
            } else {
                e.copy_from_slice(&x);
                sh.echo_delay_ms.set(f32::NAN);
            }
            proc.set_param(Param::GuardEnabled, sh.voice_gate.load(Relaxed) as u8 as f32);
            proc.set_param(Param::GuardThreshold, sh.threshold.get());
            proc.set_param(Param::GuardAttackMs, sh.attack_ms.get());
            proc.set_param(Param::GuardReleaseMs, sh.release_ms.get());
            proc.set_speaker_enabled(sh.only_me.load(Relaxed));
            let want = match &room {
                Some(_) if sh.room.load(Relaxed) => 1 + echo as u32,
                _ => 0,
            };
            if want != room_used {
                proc.set_room(room.as_ref().filter(|_| want > 0).map(|p| if want == 2 { &p.echo[..] } else { &p.raw[..] }));
                room_used = want;
            }
            proc.set_room_reduction_db(sh.room_db.get());
            proc.input.copy_from_slice(&e);
            proc.process()?;
            volume.process(&mut proc.output, sh.volume.get());
            limiter.process(&mut proc.output);
            mute.process(&mut proc.output, heard);
            out.lock().unwrap().push(proc.output.iter().copied());
            if tap.is_some() {
                taps[0].extend_from_slice(&x);
                taps[1].extend_from_slice(&r);
                taps[2].extend_from_slice(&proc.output);
            }
            sh.out_db.set(db(&proc.output));
            sh.gate_open.store(proc.stats[3] > 0.5, Relaxed);
            sh.who.store(proc.stats[10] as u32, Relaxed);
            let echo_lat = if echo { ek.latency() as f32 / 48.0 } else { 0.0 };
            monitor.tick(sh, mon, &x, &proc.output, echo_lat + proc.latency_ms());
            sh.latency_ms.set(echo_lat + proc.latency_ms() + (OUT_RESERVE + DEVICE_AHEAD) as f32 / 48.0);
            busy = 0.98 * busy + 0.02 * t0.elapsed().as_secs_f32() / 0.01;
            sh.cpu.set(busy);
        }
    }
    st.client.stop_stream().ok();
    if let Some(dir) = tap {
        let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        for (name, v) in ["micro", "reference", "sortie"].iter().zip(&taps) {
            let mut w = hound::WavWriter::create(format!("{dir}/{name}.wav"), spec).unwrap();
            v.iter().for_each(|x| w.write_sample(*x).unwrap());
            w.finalize().unwrap();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|i| amp * (std::f32::consts::TAU * 220.0 * i as f32 / SR as f32).sin()).collect()
    }

    #[test]
    fn limiter_holds_ceiling_without_steps() {
        // silence, puis voix poussée de 20 dB au-dessus du plafond
        let mut x = vec![0.0; 10 * HOP];
        x.extend(sine(50 * HOP, 8.0));
        let mut l = Limiter::default();
        x.chunks_mut(HOP).for_each(|c| l.process(c));
        assert!(x.iter().all(|v| v.abs() <= 0.891));
        let step = x.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f32::max);
        assert!(step < 0.1, "saut de {step}");
    }

    #[test]
    fn limiter_leaves_quiet_sound_alone() {
        let x = sine(20 * HOP, 0.5);
        let mut y = x.clone();
        let mut l = Limiter::default();
        y.chunks_mut(HOP).for_each(|c| l.process(c));
        for (a, b) in x.iter().zip(&y[Limiter::AHEAD - 1..]) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn mute_is_true_silence_after_one_hop() {
        let mut r = Ramp(1.0);
        let mut x = vec![0.5; HOP];
        r.process(&mut x, 0.0);
        assert!(x[0] > 0.49 && x[HOP - 1] == 0.0);
        let mut x = vec![0.5; HOP];
        r.process(&mut x, 0.0);
        assert!(x.iter().all(|v| *v == 0.0));
    }
}
