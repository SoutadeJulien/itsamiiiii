//! Réglages de l'appli, gardés dans %APPDATA%\noiseCanceller\reglages.json.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Traitement actif (sinon le micro passe tel quel).
    pub enabled: bool,
    /// Micro (identifiant WASAPI ; vide = périphérique par défaut).
    pub mic: String,
    /// Canal du micro (entrée 1 = 0).
    pub mic_channel: usize,
    /// Enceintes dont on retire l'écho (vide = par défaut).
    pub speakers: String,
    /// Sortie : le câble virtuel (vide = premier « CABLE Input » trouvé).
    pub output: String,
    pub echo: bool,
    pub echo_network: bool,
    pub voice_gate: bool,
    pub only_me: bool,
    /// Avance du filtre de voix, en millisecondes (30 à 500).
    pub lookahead_ms: u32,
    pub autostart: bool,
    /// Dernier retard d'écho mesuré (ms) : l'annulation d'écho démarre directement là.
    pub echo_delay_ms: u32,
    /// Langue de l'interface : "en" (défaut) ou "fr".
    pub language: String,
    /// Sections du panneau repliées ou ouvertes (clé : ouverte).
    pub sections: std::collections::BTreeMap<String, bool>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: true,
            mic: String::new(),
            mic_channel: 0,
            speakers: String::new(),
            output: String::new(),
            echo: true,
            echo_network: true,
            voice_gate: true,
            only_me: true,
            lookahead_ms: 150,
            autostart: false,
            echo_delay_ms: 0,
            language: "en".into(),
            sections: Default::default(),
        }
    }
}

fn path() -> Option<std::path::PathBuf> {
    let dir = std::path::PathBuf::from(std::env::var_os("APPDATA")?).join("noiseCanceller");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join("reglages.json"))
}

impl Settings {
    pub fn load() -> Self {
        path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        if let Some(p) = path() {
            let _ = std::fs::write(p, serde_json::to_string_pretty(self).unwrap());
        }
    }
}

const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";

/// Lancement au démarrage de Windows (clé « Run » de l'utilisateur).
pub fn set_autostart(on: bool) {
    use winreg::enums::*;
    let Ok((key, _)) = winreg::RegKey::predef(HKEY_CURRENT_USER).create_subkey(RUN_KEY) else { return };
    if on {
        if let Ok(exe) = std::env::current_exe() {
            let _ = key.set_value("noiseCanceller", &format!("\"{}\" --cache", exe.display()));
        }
    } else {
        let _ = key.delete_value("noiseCanceller");
    }
}
