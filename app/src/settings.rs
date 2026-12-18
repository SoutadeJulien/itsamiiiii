//! Réglages de l'appli, gardés dans %APPDATA%\noiseCanceller\reglages.json.
use serde::{Deserialize, Serialize};

pub const SENSITIVITY: u32 = 50;
/// Bruit de la pièce : réduction (dB) et durée d'enregistrement (s) par défaut.
pub const ROOM_DB: u32 = nc_core::room::REDUCTION_DB as u32;
pub const ROOM_SECS: u32 = 10;
pub const ATTACK_MS: u32 = nc_core::guard::ATTACK_MS as u32;
pub const RELEASE_MS: u32 = nc_core::guard::RELEASE_MS as u32;

/// Réglages d'une voix enregistrée.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceRule {
    pub name: String,
    /// Cette voix est coupée.
    pub cut: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Traitement actif (sinon le micro passe tel quel).
    pub enabled: bool,
    /// Micro coupé : les autres applis ne reçoivent que du silence.
    pub muted: bool,
    /// Volume ajouté à la sortie, en dB.
    pub volume_db: u32,
    /// Micro (identifiant WASAPI ; vide = périphérique par défaut).
    pub mic: String,
    /// Canal du micro (entrée 1 = 0).
    pub mic_channel: usize,
    /// Enceintes dont on retire l'écho (vide = par défaut).
    pub speakers: String,
    /// Sortie : le câble virtuel (vide = premier « CABLE Input » trouvé).
    pub output: String,
    /// Où écouter son propre micro (vide = sortie par défaut de Windows).
    pub monitor: String,
    pub echo: bool,
    pub echo_network: bool,
    pub voice_gate: bool,
    pub only_me: bool,
    /// Nom et état des voix enregistrées, par identifiant (voir `profile`).
    pub voices: std::collections::BTreeMap<u32, VoiceRule>,
    /// Sensibilité du filtre de voix, en % (50 = seuil d'origine ; plus haut = s'ouvre sur une voix plus faible).
    pub sensitivity: u32,
    /// Ouverture et fermeture du filtre de voix, en millisecondes.
    pub attack_ms: u32,
    pub release_ms: u32,
    /// Retire le bruit de la pièce enregistré (`piece.json`), de `room_db` dB au plus.
    pub room: bool,
    pub room_db: u32,
    pub room_secs: u32,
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
            muted: false,
            volume_db: 0,
            mic: String::new(),
            mic_channel: 0,
            speakers: String::new(),
            output: String::new(),
            monitor: String::new(),
            echo: true,
            echo_network: true,
            voice_gate: true,
            only_me: true,
            voices: Default::default(),
            sensitivity: SENSITIVITY,
            attack_ms: ATTACK_MS,
            release_ms: RELEASE_MS,
            room: false,
            room_db: ROOM_DB,
            room_secs: ROOM_SECS,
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
    /// Voix coupées : un bit par identifiant.
    pub fn cut_voices(&self) -> u64 {
        self.voices.iter().filter(|(id, v)| v.cut && **id < 64).fold(0, |m, (id, _)| m | 1 << id)
    }

    /// Seuil de probabilité de voix : 0,95 à 0 %, 0,85 à 50 % (d'origine), 0,25 à 100 %.
    /// Mesuré sur la conversation de test baissée de 20 dB : à 0,85, 18 % de ta voix est coupée ; à 0,40, 3 %.
    pub fn voice_threshold(&self) -> f32 {
        let s = self.sensitivity.min(100) as f32 / 50.0;
        if s <= 1.0 { 0.95 - 0.10 * s } else { 0.85 - 0.60 * (s - 1.0) }
    }

    pub fn load() -> Self {
        path()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self) {
        // essai (NC_FILE) lancé à côté de l'appli : sa copie, lue au démarrage, écraserait la sienne
        if std::env::var_os("NC_FILE").is_some() {
            return;
        }
        if let Some(p) = path() {
            let _ = std::fs::write(p, serde_json::to_string_pretty(self).unwrap());
        }
    }
}

const RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";

/// L'exe a été renommé ou déplacé : le lancement avec Windows suit (il ne change pas si l'ancien existe encore).
pub fn repair_autostart() {
    let key = winreg::RegKey::predef(winreg::enums::HKEY_CURRENT_USER).open_subkey(RUN_KEY);
    let Ok(cmd) = key.and_then(|k| k.get_value::<String, _>("noiseCanceller")) else { return };
    if cmd.split('"').nth(1).is_some_and(|exe| !std::path::Path::new(exe).exists()) {
        set_autostart(true);
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voix_coupees_relues_telles_quelles() {
        let mut s = Settings::default();
        s.voices.insert(1, VoiceRule { name: "Ana".into(), cut: false });
        s.voices.insert(3, VoiceRule { name: "Léo".into(), cut: true });
        let r: Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(r, s);
        assert_eq!(r.cut_voices(), 1 << 3);
    }
}
