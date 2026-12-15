//! Chaîne anti-écho complète hors ligne (AEC3 + réseau + aigus du micro), avec le code de l'appli.
//!     nc-res <micro.wav> <enceintes.wav> <sortie.wav> [force du réseau, défaut 0,5 ; 0 = sans réseau]
use nc_app::echo::{EchoKiller, Residual, HOP};

fn read(p: &str) -> Vec<f32> {
    let mut r = hound::WavReader::open(p).expect(p);
    let s = r.spec();
    assert_eq!(s.sample_rate, 48000);
    let ch = s.channels as usize;
    let v: Vec<f32> = r.samples::<f32>().map(|x| x.unwrap()).collect();
    v.chunks(ch).map(|f| f[0]).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (mic, spk) = (read(&a[1]), read(&a[2]));
    let strength: f32 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(0.5);
    let res = (strength > 0.0).then(|| {
        let mut r = Residual::new(nc_app::RES_ONNX, nc_app::RES_BANDS).expect("réseau");
        r.strength = strength;
        if let Some(v) = std::env::var("NC_FLOOR").ok().and_then(|v| v.parse().ok()) {
            r.floor = v;
        }
        if let Some(v) = std::env::var("NC_RELEASE").ok().and_then(|v| v.parse().ok()) {
            r.release = v;
        }
        r
    });
    let mut ek = EchoKiller::new(1000.0, res, 0);
    let lat = ek.latency();
    let n = mic.len() / HOP * HOP;
    let mut out = Vec::with_capacity(n + lat);
    let mut o = vec![0.0f32; HOP];
    let t0 = std::time::Instant::now();
    for i in (0..n + lat + HOP).step_by(HOP) {
        let m: Vec<f32> = (i..i + HOP).map(|k| mic.get(k).copied().unwrap_or(0.0)).collect();
        let s: Vec<f32> = (i..i + HOP).map(|k| spk.get(k).copied().unwrap_or(0.0)).collect();
        ek.process(&m, &s, &mut o);
        out.extend_from_slice(&o);
    }
    let el = t0.elapsed().as_secs_f64();
    eprintln!("latence {:.1} ms, RTF {:.3}, retard estimé {} ms", lat as f32 / 48.0, el / (n as f64 / 48000.0), ek.delay_ms);
    let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(&a[3], spec).unwrap();
    for v in &out[lat..lat + n] {
        w.write_sample(*v).unwrap();
    }
    w.finalize().unwrap();
}
