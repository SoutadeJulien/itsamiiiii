//! Langue de l'interface : anglais par défaut, français au choix (réglage `language`).
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static FRENCH: AtomicBool = AtomicBool::new(false);

pub fn set_language(code: &str) {
    FRENCH.store(code == "fr", Relaxed);
}

pub fn fr() -> bool {
    FRENCH.load(Relaxed)
}

/// Texte fixe dans la langue choisie.
pub fn t(en: &'static str, fr: &'static str) -> &'static str {
    if self::fr() {
        fr
    } else {
        en
    }
}

/// Texte formaté dans la langue choisie : `tf!("{} s", "{} s", n)`.
#[macro_export]
macro_rules! tf {
    ($en:literal, $fr:literal $(, $a:expr)* $(,)?) => {
        if $crate::i18n::fr() { format!($fr $(, $a)*) } else { format!($en $(, $a)*) }
    };
}
