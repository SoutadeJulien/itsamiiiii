//! Essai du moteur temps réel sans panneau : nc-live <secondes> [morceau du nom de la sortie]
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use nc_app::engine::{list_devices, Engine, Shared};
use nc_app::settings::Settings;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let secs: u64 = a.get(1).map(|s| s.parse().unwrap()).unwrap_or(10);
    let mut s = Settings::load(); // mêmes réglages que l'appli
    s.output = String::new();
    if let Some(name) = a.get(2) {
        let outs = list_devices(wasapi::Direction::Render);
        s.output = outs.iter().find(|(_, n)| n.to_lowercase().contains(&name.to_lowercase())).map(|(i, _)| i.clone()).expect("sortie");
    }
    if let Some(d) = std::env::var("NC_DELAY").ok().and_then(|v| v.parse().ok()) {
        s.echo_delay_ms = d;
    }
    if std::env::var("NC_NOGATE").is_ok() {
        s.voice_gate = false;
    }
    let sh = Arc::new(Shared::default());
    let e = Engine::start(&s, sh.clone());
    let (mut t0, mut m0, mut o0) = (std::time::Instant::now(), 0u64, 0u64);
    for _ in 0..secs {
        std::thread::sleep(std::time::Duration::from_secs(1));
        let t = t0.elapsed().as_secs_f64();
        let (m, o) = (sh.mic_count.load(Relaxed), sh.out_count.load(Relaxed));
        print!("débit micro {:7.0}/s sortie {:7.0}/s  ", (m - m0) as f64 / t, (o - o0) as f64 / t);
        (t0, m0, o0) = (std::time::Instant::now(), m, o);
        println!("micro {:6.1} enceintes {:6.1} sortie {:6.1} ouvert {} qui {} écho {:4.0} ms retard {:4.0} ms calcul {:4.1} % coupures {} | {}",
            sh.mic_db.get(), sh.speakers_db.get(), sh.out_db.get(), sh.gate_open.load(Relaxed) as u8, sh.who.load(Relaxed),
            sh.echo_delay_ms.get(), sh.latency_ms.get(), sh.cpu.get() * 100.0, sh.dropouts.load(Relaxed), sh.status.lock().unwrap());
    }
    println!("{:?}", sh.names.lock().unwrap());
    e.stop();
}
