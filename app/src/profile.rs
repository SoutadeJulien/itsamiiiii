//! Ta voix, gardée dans %APPDATA%\noiseCanceller\voix :
//!   profil.json        empreinte vocale + seuils (inscription dans l'appli, ~2 min de lecture)
//!   toi.onnx           détecteur affiné sur ta voix (facultatif, plus précis : prioritaire)
//!   enregistrement.wav ce que tu as lu à l'inscription (sert aussi à l'affinage)
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::i18n::t;
use crate::tf;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Profile {
    pub print: Vec<f32>,
    /// Tranches de 1 s de voix utilisées.
    pub slices: usize,
    pub me: f32,
    pub other: f32,
    /// Date de l'inscription (secondes depuis 1970).
    pub when: u64,
}

/// Bruit de la pièce vide, par fréquence (`piece.json`). L'anti-écho baisse aussi un peu ce bruit :
/// on garde le profil avec et sans, pour que le bon serve quand on l'active ou le coupe.
#[derive(Clone, Serialize, Deserialize)]
pub struct Room {
    /// Micro et entrée enregistrés : un autre micro n'a pas le même bruit.
    pub mic: String,
    pub channel: usize,
    pub raw: Vec<f32>,
    pub echo: Vec<f32>,
}

fn room_path() -> Option<PathBuf> {
    Some(dir()?.parent()?.join("piece.json"))
}

pub fn load_room(mic: &str, channel: usize) -> Option<Room> {
    let r: Room = serde_json::from_str(&std::fs::read_to_string(room_path()?).ok()?).ok()?;
    (r.mic == mic && r.channel == channel).then_some(r)
}

pub fn save_room(r: &Room) -> Result<(), String> {
    let p = room_path().ok_or(t("%APPDATA% folder not found.", "Dossier %APPDATA% introuvable."))?;
    std::fs::write(p, serde_json::to_string(r).unwrap()).map_err(|e| e.to_string())
}

/// Ce que l'appli sait de ta voix.
pub enum Voice {
    None,
    Print(Profile),
    /// Détecteur affiné, avec ses seuils (toi, autre) s'ils sont connus.
    Tuned(Vec<u8>, Option<(f32, f32)>),
}

#[derive(Deserialize)]
struct TunedInfo {
    me: f32,
    other: f32,
}

pub fn dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var_os("APPDATA")?).join("noiseCanceller").join("voix");
    std::fs::create_dir_all(&d).ok()?;
    Some(d)
}

pub fn load() -> Voice {
    let Some(d) = dir() else { return Voice::None };
    if let Ok(b) = std::fs::read(d.join("toi.onnx")) {
        let thr = std::fs::read_to_string(d.join("toi.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<TunedInfo>(&s).ok())
            .map(|t| (t.me, t.other));
        return Voice::Tuned(b, thr);
    }
    std::fs::read_to_string(d.join("profil.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Profile>(&s).ok())
        .filter(|p| p.print.len() == nc_core::speaker::EMB)
        .map_or(Voice::None, Voice::Print)
}

/// Résumé pour le panneau.
pub fn describe() -> String {
    match load() {
        Voice::None => t("Not recorded yet: other voices are not cut.", "Pas encore enregistrée : les autres voix ne sont pas coupées.").into(),
        Voice::Print(p) => tf!("Voiceprint ({} s of speech).", "Empreinte vocale ({} s de voix).", p.slices / 2 + 1),
        Voice::Tuned(..) => t("Detector fine-tuned on your voice.", "Détecteur affiné sur ta voix.").into(),
    }
}

/// Calcule l'empreinte d'un enregistrement (48 kHz) et l'enregistre. Renvoie un message d'erreur sinon.
pub fn enroll(x48k: &[f32]) -> Result<Profile, String> {
    let p = nc_core::enroll_profile(x48k)?.ok_or(t("No voice heard: check the selected microphone.", "Aucune voix entendue : vérifie le micro choisi."))?;
    if p.slices < 40 {
        return Err(tf!(
            "Not enough speech ({} s): read the whole text, without long pauses.",
            "Trop peu de voix ({} s) : lis le texte jusqu'au bout, sans longues pauses.",
            p.slices / 2 + 1
        ));
    }
    let prof = Profile {
        print: p.print.to_vec(),
        slices: p.slices,
        me: p.me,
        other: p.other,
        when: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
    };
    let d = dir().ok_or(t("%APPDATA% folder not found.", "Dossier %APPDATA% introuvable."))?;
    let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    if let Ok(mut w) = hound::WavWriter::create(d.join("enregistrement.wav"), spec) {
        for v in x48k {
            let _ = w.write_sample(*v);
        }
        let _ = w.finalize();
    }
    std::fs::write(d.join("profil.json"), serde_json::to_string(&prof).unwrap()).map_err(|e| e.to_string())?;
    Ok(prof)
}

/// L'enregistrement de l'inscription existe (nécessaire à l'affinage).
pub fn has_recording() -> bool {
    dir().is_some_and(|d| d.join("enregistrement.wav").exists())
}

/// Oublie ta voix (empreinte et détecteur affiné).
pub fn forget() {
    if let Some(d) = dir() {
        let _ = std::fs::remove_file(d.join("profil.json"));
        let _ = std::fs::remove_file(d.join("toi.onnx"));
        let _ = std::fs::remove_file(d.join("toi.json"));
    }
}

/// Texte à lire dans la langue de l'interface.
pub fn reading() -> &'static str {
    t(READING_EN, READING)
}

/// Text to read during enrollment (English): varied sounds and intonations, about 2 minutes.
pub const READING_EN: &str = "Hello, I'm reading this text so that the software can learn my voice. \
I speak normally, at my usual distance from the microphone, as if I were on a call with friends.

The little grey cat hid under the kitchen table during the storm. When the thunder rumbled, \
it ran straight up to the attic without looking back.

Can you hear me clearly? I think the sound is better today! We start the game in five minutes, \
and we're still missing two players.

One, two, three, four, five, six, seven, eight, nine, ten. Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.

Our holiday by the sea was wonderful: we swam every morning, ate vanilla ice cream \
and watched the sun set behind the rocks.

Careful, don't touch that! Well, all right, go ahead, but gently. There, that's perfect, thank you very much.

To make a good pancake batter, you need flour, eggs, milk, a pinch of salt and a little \
melted butter. Let it rest for an hour, then cook it over a high heat.

I think tomorrow's meeting could be moved to Thursday, if everyone agrees. \
Send me a message when you have the answer.

The three forty-two train will leave slightly late. Passengers are asked to go \
to platform number seven.

Thank you, that's it! You can stop the recording.";

/// Texte à lire pendant l'inscription : phrases variées (sons, intonations), environ 2 minutes.
pub const READING: &str = "Bonjour, je m'appelle comme je veux, et je lis ce texte pour que le logiciel apprenne ma voix. \
Je parle normalement, à ma distance habituelle du micro, comme si j'étais en appel avec des amis.

Le petit chat gris s'est caché sous la table de la cuisine pendant l'orage. Quand le tonnerre a grondé, \
il a filé jusqu'au grenier sans demander son reste.

Est-ce que tu m'entends bien ? Je trouve que le son est meilleur aujourd'hui ! On commence la partie dans \
cinq minutes, il nous manque encore deux joueurs.

Un, deux, trois, quatre, cinq, six, sept, huit, neuf, dix. Lundi, mardi, mercredi, jeudi, vendredi, samedi, dimanche.

Les vacances au bord de la mer étaient formidables : nous avons nagé tous les matins, mangé des glaces \
à la vanille et regardé le soleil se coucher derrière les rochers.

Attention, ne touche pas à ça ! Bon, d'accord, vas-y, mais doucement. Voilà, c'est parfait, merci beaucoup.

Pour préparer une bonne pâte à crêpes, il faut de la farine, des œufs, du lait, une pincée de sel et un peu \
de beurre fondu. On laisse reposer une heure, puis on fait cuire à feu vif.

Je pense que la réunion de demain pourrait être déplacée à jeudi, si tout le monde est d'accord. \
Envoie-moi un message quand tu as la réponse.

Le train de quinze heures quarante-deux partira avec un léger retard. Les voyageurs sont priés de se \
présenter quai numéro sept.

Merci, c'est terminé ! Tu peux arrêter l'enregistrement.";
