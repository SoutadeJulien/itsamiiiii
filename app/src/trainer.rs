//! « Améliorer la reconnaissance » : affine le détecteur « toi / pas toi » sur ta voix, chez toi.
//!
//! Tout se passe dans %LOCALAPPDATA%\noiseCanceller\affinage :
//!   uv\            gestionnaire Python (astral.sh, licence MIT/Apache), téléchargé une fois
//!   env\           Python 3.12 + PyTorch (processeur) + quelques paquets, installés une fois (~1 Go)
//!   donnees\       voix d'exemple, bruits et modèle de départ (paquet d'affinage, ~320 Mo,
//!                  téléchargé depuis la Release GitHub « donnees-v1 », ou pris à côté de l'exe)
//!   affiner.py     l'entraîneur (tools/train_toi/affiner.py, intégré à l'appli)
//! Résultat : toi.onnx + toi.json dans le dossier de la voix (voir `profile`).
//! Téléchargements : curl.exe et tar.exe de Windows ; fenêtres de console cachées.
use std::io::{BufRead, BufReader};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::i18n::t;
use crate::tf;

const AFFINER_PY: &str = include_str!("../../tools/train_toi/affiner.py");
/// Version figée : une nouvelle version de uv ne doit pas pouvoir casser l'installation.
const UV_URL: &str = "https://github.com/astral-sh/uv/releases/download/0.13.16/uv-x86_64-pc-windows-msvc.zip";
const UV_SHA256: &str = "340717c4fb84fe07e4ffe8fa44c2108626992f7a0c8607dfe780ff7cb915c351";
/// Versions figées ensemble (onnx2torch tire torchvision, qui tire torch : tout doit concorder).
/// Les roues Windows de PyPI sont celles pour processeur.
const PACKAGES: &[&str] = &[
    "torch==2.9.1",
    "torchaudio==2.9.1",
    "torchvision==0.24.1",
    "numpy<2.3",
    "scipy",
    "soundfile",
    "onnx==1.23.2",
    "onnx2torch==1.5.15",
    "onnxslim==0.1.99",
    // DLL Visual C++ dont PyTorch a besoin, absentes d'un Windows neuf (voir `copy_vc_runtime`)
    "msvc-runtime==14.51.36231",
];
const NO_WINDOW: u32 = 0x0800_0000;
/// Paquet d'affinage (tools/train_toi/build_pack.py), publié une fois dans sa propre Release GitHub.
const DATA_URL: &str = "https://github.com/SoutadeJulien/itsamiiiii/releases/download/donnees-v1/affinage-donnees.zip";
const DATA_SHA256: &str = "54f9b4c4cf2d620587bfb672771b47e8ec4ca5b3a98786afe8c62ab4522a1802";

/// Empreinte SHA-256 d'un fichier, en hexadécimal.
fn sha256(path: &Path) -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut h = Sha256::new();
    std::io::copy(&mut f, &mut h).map_err(|e| e.to_string())?;
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

#[derive(Clone, Default)]
pub struct Progress {
    pub running: bool,
    /// Voix en cours d'affinage.
    pub voice: u32,
    /// Étape en cours (texte pour le panneau).
    pub step: String,
    /// Avancement de l'affinage (0..1), quand on le connaît.
    pub frac: Option<f32>,
    /// Message final : réussite ou erreur.
    pub done: Option<Result<String, String>>,
}

pub struct Trainer {
    pub state: Arc<Mutex<Progress>>,
    child: Arc<Mutex<Option<Child>>>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
}

fn root() -> Result<PathBuf, String> {
    let d = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("%LOCALAPPDATA% introuvable")?).join("noiseCanceller").join("affinage");
    std::fs::create_dir_all(&d).map_err(|e| e.to_string())?;
    Ok(d)
}

impl Default for Trainer {
    fn default() -> Self {
        Self { state: Default::default(), child: Default::default(), cancel: Default::default() }
    }
}

impl Trainer {
    pub fn start(&self, id: u32) {
        let mut st = self.state.lock().unwrap();
        if st.running {
            return;
        }
        *st = Progress { running: true, voice: id, step: t("Preparing…", "Préparation…").into(), ..Default::default() };
        drop(st);
        self.cancel.store(false, std::sync::atomic::Ordering::Relaxed);
        let (state, child, cancel) = (self.state.clone(), self.child.clone(), self.cancel.clone());
        std::thread::spawn(move || {
            let r = run(id, &state, &child, &cancel);
            let mut st = state.lock().unwrap();
            st.running = false;
            st.frac = None;
            st.done = Some(if cancel.load(std::sync::atomic::Ordering::Relaxed) { Err(t("Fine-tuning cancelled.", "Affinage annulé.").into()) } else { r });
        });
    }

    pub fn cancel(&self) {
        self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(c) = self.child.lock().unwrap().as_mut() {
            let _ = c.kill();
        }
    }
}

fn set_step(state: &Mutex<Progress>, s: &str) {
    let mut st = state.lock().unwrap();
    st.step = s.into();
    st.frac = None;
}

/// Lance une commande cachée, garde la main pour l'annuler, renvoie (réussite, dernières lignes).
fn exec(cmd: &mut Command, child: &Mutex<Option<Child>>, mut on_line: impl FnMut(&str)) -> Result<(), String> {
    let mut c = cmd
        .creation_flags(NO_WINDOW)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("{:?} : {e}", cmd.get_program()))?;
    let out = c.stdout.take().unwrap();
    let err = c.stderr.take().unwrap();
    *child.lock().unwrap() = Some(c);
    let errs = std::thread::spawn(move || BufReader::new(err).lines().map_while(Result::ok).collect::<Vec<_>>());
    for line in BufReader::new(out).lines().map_while(Result::ok) {
        on_line(&line);
    }
    let errs = errs.join().unwrap_or_default();
    let status = child.lock().unwrap().take().map(|mut c| c.wait());
    match status {
        Some(Ok(s)) if s.success() => Ok(()),
        _ => Err(errs.iter().rev().take(3).rev().cloned().collect::<Vec<_>>().join(" / ")),
    }
}

fn download(url: &str, to: &Path, child: &Mutex<Option<Child>>) -> Result<(), String> {
    exec(Command::new("curl.exe").args(["-L", "--fail", "--retry", "3", "-s", "-o"]).arg(to).arg(url), child, |_| {})
        .map_err(|e| tf!("Download failed ({}): {}", "Téléchargement impossible ({}) : {}", url, e))
}

fn unzip(zip: &Path, into: &Path, child: &Mutex<Option<Child>>) -> Result<(), String> {
    std::fs::create_dir_all(into).map_err(|e| e.to_string())?;
    exec(Command::new("tar.exe").arg("-xf").arg(zip).arg("-C").arg(into), child, |_| {}).map_err(|e| tf!("Unpacking failed: {}", "Décompression impossible : {}", e))
}

/// Commande Python ou uv à l'abri des réglages Python de l'utilisateur.
fn isolated(program: &Path) -> Command {
    let mut c = Command::new(program);
    c.env_remove("PYTHONHOME").env_remove("PYTHONPATH").env("UV_NO_CONFIG", "1");
    c
}

/// Le paquet msvc-runtime pose ses DLL dans Scripts, où PyTorch ne les cherche pas (le python.exe
/// d'un environnement virtuel relance celui d'origine) : on les met à côté des siennes.
fn copy_vc_runtime(env: &Path) -> std::io::Result<()> {
    let lib = env.join("Lib").join("site-packages").join("torch").join("lib");
    for f in std::fs::read_dir(env.join("Scripts"))? {
        let f = f?;
        let name = f.file_name().to_string_lossy().to_lowercase();
        if name.ends_with(".dll") && (name.starts_with("msvcp140") || name.starts_with("vcruntime140")) {
            std::fs::copy(f.path(), lib.join(&name))?;
        }
    }
    Ok(())
}

/// L'environnement se charge-t-il vraiment ? (Python désinstallé, DLL manquante, fichier abîmé...)
fn check_env(py: &Path, child: &Mutex<Option<Child>>) -> Result<(), String> {
    exec(isolated(py).args(["-c", "import torch, torchaudio, torchvision, scipy.signal, soundfile, onnx, onnx2torch, onnxslim"]), child, |_| {})
}

fn run(id: u32, state: &Mutex<Progress>, child: &Mutex<Option<Child>>, cancel: &std::sync::atomic::AtomicBool) -> Result<String, String> {
    let stop = || cancel.load(std::sync::atomic::Ordering::Relaxed);
    let voice = crate::profile::dir(id).ok_or(t("Voice folder not found.", "Dossier de la voix introuvable."))?;
    if !voice.join("enregistrement.wav").exists() || !voice.join("profil.json").exists() {
        return Err(t("Record this voice first.", "Enregistre d'abord cette voix.").into());
    }
    let root = root()?;
    // 1. gestionnaire Python
    let uv = root.join("uv").join("uv.exe");
    if !uv.exists() {
        set_step(state, t("Downloading the Python manager…", "Téléchargement du gestionnaire Python…"));
        let zip = root.join("uv.zip");
        download(UV_URL, &zip, child)?;
        if stop() {
            return Err(String::new());
        }
        if sha256(&zip)? != UV_SHA256 {
            let _ = std::fs::remove_file(&zip);
            return Err(t("The Python manager download is damaged. Try again.", "Le gestionnaire Python téléchargé est abîmé. Réessaie.").into());
        }
        unzip(&zip, &root.join("uv"), child)?;
        let _ = std::fs::remove_file(zip);
    }
    if stop() {
        return Err(String::new());
    }
    // 2. Python + PyTorch
    let env = root.join("env");
    let py = env.join("Scripts").join("python.exe");
    let ready = root.join("env.ok");
    let mut usable = false;
    if ready.exists() {
        set_step(state, t("Checking Python…", "Vérification de Python…"));
        usable = check_env(&py, child).is_ok();
        if stop() {
            return Err(String::new());
        }
    }
    if !usable {
        let _ = std::fs::remove_file(&ready);
        set_step(state, t("Installing Python…", "Installation de Python…"));
        let uv_env = |c: &mut Command| {
            c.env("UV_CACHE_DIR", root.join("cache")).env("UV_PYTHON_INSTALL_DIR", root.join("python"));
        };
        let mut c = isolated(&uv);
        // toujours notre propre Python : celui du PC peut être désinstallé ou mis à jour
        c.args(["venv", "--managed-python", "--python", "3.12", "--clear"]).arg(&env);
        uv_env(&mut c);
        exec(&mut c, child, |_| {}).map_err(|e| tf!("Python installation failed: {}", "Installation de Python impossible : {}", e))?;
        if stop() {
            return Err(String::new());
        }
        set_step(state, t("Downloading PyTorch (~250 MB, only once)…", "Téléchargement de PyTorch (~250 Mo, une seule fois)…"));
        let mut c = isolated(&uv);
        c.args(["pip", "install", "--python"]).arg(&py).args(PACKAGES);
        uv_env(&mut c);
        exec(&mut c, child, |_| {}).map_err(|e| tf!("PyTorch installation failed: {}", "Installation de PyTorch impossible : {}", e))?;
        if stop() {
            return Err(String::new());
        }
        set_step(state, t("Checking Python…", "Vérification de Python…"));
        copy_vc_runtime(&env).map_err(|e| tf!("PyTorch installation failed: {}", "Installation de PyTorch impossible : {}", e))?;
        check_env(&py, child).map_err(|e| tf!("PyTorch does not start on this PC: {}", "PyTorch ne démarre pas sur ce PC : {}", e))?;
        std::fs::write(&ready, "ok").map_err(|e| e.to_string())?;
    }
    if stop() {
        return Err(String::new());
    }
    // 3. données
    let data = root.join("donnees");
    if !data.join("modele").join("campplus.onnx").exists() {
        // à côté de l'exe si on l'y a mis (hors ligne), sinon téléchargé depuis GitHub
        let local = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("affinage-donnees.zip"))).filter(|p| p.exists());
        let (zip, fetched) = match local {
            Some(p) => (p, false),
            None => {
                set_step(state, t("Downloading sample voices (~320 MB, only once)…", "Téléchargement des voix d'exemple (~320 Mo, une seule fois)…"));
                let p = root.join("affinage-donnees.zip");
                download(DATA_URL, &p, child)?;
                if stop() {
                    return Err(String::new());
                }
                set_step(state, t("Checking the download…", "Vérification du téléchargement…"));
                if sha256(&p)? != DATA_SHA256 {
                    let _ = std::fs::remove_file(&p);
                    return Err(t("The sample voice pack is damaged. Try again.", "Le paquet de voix d'exemple est abîmé. Réessaie.").into());
                }
                (p, true)
            }
        };
        set_step(state, t("Unpacking sample voices…", "Décompression des voix d'exemple…"));
        let _ = std::fs::remove_dir_all(&data);
        unzip(&zip, &data, child)?;
        if fetched {
            let _ = std::fs::remove_file(&zip);
        }
    }
    if stop() {
        return Err(String::new());
    }
    // 4. affinage
    let script = root.join("affiner.py");
    std::fs::write(&script, AFFINER_PY).map_err(|e| e.to_string())?;
    let out = root.join("toi.onnx");
    let mut result = Err(t("Fine-tuning stopped without a message.", "L'affinage s'est arrêté sans message.").to_string());
    let mut c = isolated(&py);
    c.env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .arg(&script)
        .arg("--voix")
        .arg(voice.join("enregistrement.wav"))
        .arg("--profil")
        .arg(voice.join("profil.json"))
        .arg("--donnees")
        .arg(&data)
        .arg("--sortie")
        .arg(&out)
        .arg("--langue")
        .arg(if crate::i18n::fr() { "fr" } else { "en" });
    let r = exec(&mut c, child, |line| {
        let mut st = state.lock().unwrap();
        if let Some(s) = line.strip_prefix("ETAPE ") {
            st.step = format!("{s}…");
        } else if let Some(p) = line.strip_prefix("PROGRES ") {
            let v: Vec<f32> = p.split(' ').filter_map(|x| x.parse().ok()).collect();
            if v.len() >= 3 && v[0] > 0.0 {
                st.frac = Some(v[0] / v[1]);
                let left = v[2] / v[0] * (v[1] - v[0]);
                st.step = tf!("Fine-tuning: about {:.0} min left…", "Affinage : encore environ {:.0} min…", (left / 60.0).ceil());
            }
        } else if let Some(s) = line.strip_prefix("FINI ") {
            result = Ok(s.to_string());
        } else if let Some(s) = line.strip_prefix("ERREUR ") {
            result = Err(s.to_string());
        }
    });
    if let (Err(e), Err(_)) = (&r, &result) {
        if !e.is_empty() {
            result = Err(tf!("Fine-tuning failed: {}", "L'affinage a échoué : {}", e));
        }
    }
    let msg = result?;
    std::fs::copy(&out, voice.join("toi.onnx")).map_err(|e| e.to_string())?;
    std::fs::copy(root.join("toi.json"), voice.join("toi.json")).map_err(|e| e.to_string())?;
    Ok(msg)
}
