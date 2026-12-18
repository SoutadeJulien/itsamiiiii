//! Outil en ligne de commande pour tester nc-core en natif.
//!
//!   nc-cli process <entrée.wav> <sortie.wav> [--mode raw|guard] [--voice empreinte.bin] [--lookahead N] [--csv stats.csv]
//!   nc-cli enroll <ta_voix.wav> <empreinte.bin>   (empreinte vocale : 512 f32 petit-boutistes)
//!   nc-cli eval <voix_propre.wav> <bruit.wav> [--snr 0] [--lookahead N] [--out dossier]
//!
//! `eval` mélange une voix propre et un bruit au SNR demandé, passe le mélange dans chaque mode (raw, guard)
//! et mesure, en alignant sur la latence :
//!   - SI-SDR (dB) par rapport à la voix propre : plus c'est haut, mieux c'est ;
//!   - résidu (dB) : niveau de sortie là où la voix propre est silencieuse (bruit qui passe encore) ;
//!   - vitesse : facteur temps réel (temps de calcul / durée du son ; < 1 = tient le temps réel).

use std::time::Instant;

use nc_core::speaker::Voice;
use nc_core::{Param, Processor, HOP, SAMPLE_RATE};

fn read_mono(path: &str) -> Vec<f32> {
    let mut r = hound::WavReader::open(path).unwrap_or_else(|e| panic!("{path} : {e}"));
    let spec = r.spec();
    let ch = spec.channels as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.unwrap() as f32 * scale).collect()
        }
    };
    let mono: Vec<f32> = raw.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
    if spec.sample_rate as usize == SAMPLE_RATE {
        mono
    } else {
        // rééchantillonnage linéaire : suffisant pour des tests
        let ratio = spec.sample_rate as f64 / SAMPLE_RATE as f64;
        let n = (mono.len() as f64 / ratio) as usize;
        (0..n)
            .map(|i| {
                let t = i as f64 * ratio;
                let k = t as usize;
                let f = (t - k as f64) as f32;
                let a = mono[k];
                let b = *mono.get(k + 1).unwrap_or(&a);
                a + (b - a) * f
            })
            .collect()
    }
}

fn write_mono(path: &str, x: &[f32]) {
    let spec = hound::WavSpec { channels: 1, sample_rate: SAMPLE_RATE as u32, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for &s in x {
        w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16).unwrap();
    }
    w.finalize().unwrap();
}

struct Run {
    out: Vec<f32>,
    stats: Vec<nc_core::Stats>,
    heard: Vec<u32>,
    /// Trame la plus longue à calculer (ms).
    worst_ms: f64,
    rtf: f64,
    latency: usize,
}

fn run(input: &[f32], mode: &str, lookahead: usize) -> Run {
    let mut p = Processor::new(lookahead).expect("création");
    // réglage facultatif : --threshold <p>
    let args: Vec<String> = std::env::args().collect();
    if let Some(v) = arg(&args, "--threshold") {
        p.set_param(Param::GuardThreshold, v.parse().expect("--threshold"));
    }
    let guard = match mode {
        "raw" => false,
        "guard" => true,
        _ => panic!("--mode raw|guard"),
    };
    p.set_param(Param::GuardEnabled, guard as u8 as f32);
    // --voice et --toi se répètent (une voix chacun, numérotées dans l'ordre) ; --cut 2 coupe la voix 2 ;
    // --loose laisse passer les voix non enregistrées
    let num = |f: &str, d: f32| arg(&args, f).map_or(d, |v| v.parse().expect(f));
    let mut voices: Vec<Voice> = Vec::new();
    for w in args.windows(2) {
        let id = voices.len() as u32 + 1;
        match w[0].as_str() {
            "--voice" => {
                let print = nc_core::speaker::read_print(&std::fs::read(&w[1]).expect("empreinte")).expect("empreinte : 2048 octets attendus");
                voices.push(Voice::from_print(id, print, num("--me", 0.38), num("--other", 0.28)));
            }
            "--toi" => {
                // juste après un --voice : même personne, empreinte et détecteur affiné
                let (v, thr) = match voices.pop_if(|v| v.tuned.is_none()) {
                    Some(v) => (v, None),
                    None => (Voice { id, print: None, tuned: None, pass: true }, Some((num("--me", 2.0), num("--other", -4.65)))),
                };
                voices.push(v.with_tuned(&std::fs::read(&w[1]).expect("modèle toi"), thr).expect("modèle toi"));
            }
            _ => {}
        }
    }
    p.set_voices(voices, false).expect("voix");
    let cut = args.windows(2).filter(|w| w[0] == "--cut").fold(0, |m, w| m | 1u64 << w[1].parse::<u32>().expect("--cut"));
    p.set_voice_rules(cut, !args.iter().any(|a| a == "--loose"));
    if let (Some(g), Some(t)) = (p.speaker_gate(), arg(&args, "--min-voiced")) {
        g.set_min_voiced(t.parse().unwrap());
    }
    // --room pièce_vide.wav [--room-db 10]
    if let Some(v) = arg(&args, "--room") {
        let mut l = nc_core::room::Learner::default();
        read_mono(v).chunks_exact(nc_core::room::HOP).for_each(|c| l.push(c));
        p.set_room(Some(&l.finish().expect("pièce : trop court")));
        if let Some(d) = arg(&args, "--room-db") {
            p.set_room_reduction_db(d.parse().unwrap());
        }
    }
    let hop = HOP;
    let latency = (p.latency_ms() * SAMPLE_RATE as f32 / 1000.0).round() as usize;
    let mut out = Vec::with_capacity(input.len() + latency + hop);
    let (mut stats, mut heard, mut worst_ms) = (Vec::new(), Vec::new(), 0f64);
    // on ajoute du silence à la fin pour récupérer la queue retardée
    let mut padded = input.to_vec();
    padded.resize(input.len() + latency + hop, 0.0);
    let t0 = Instant::now();
    for chunk in padded.chunks(hop) {
        p.input[..chunk.len()].copy_from_slice(chunk);
        p.input[chunk.len()..].fill(0.0);
        let t = Instant::now();
        p.process().expect("traitement");
        worst_ms = worst_ms.max(t.elapsed().as_secs_f64() * 1000.0);
        out.extend_from_slice(&p.output);
        stats.push(p.stats);
        heard.push(p.heard());
    }
    let rtf = t0.elapsed().as_secs_f64() / (padded.len() as f64 / SAMPLE_RATE as f64);
    // aligne sur l'entrée
    let out = out[latency.min(out.len())..][..input.len()].to_vec();
    Run { out, stats, heard, worst_ms, rtf, latency }
}

fn si_sdr(est: &[f32], reference: &[f32]) -> f64 {
    let dot: f64 = est.iter().zip(reference).map(|(a, b)| *a as f64 * *b as f64).sum();
    let rr: f64 = reference.iter().map(|b| (*b as f64).powi(2)).sum();
    let a = dot / rr.max(1e-12);
    let mut num = 0.0;
    let mut den = 0.0;
    for (e, r) in est.iter().zip(reference) {
        let t = a * *r as f64;
        num += t * t;
        den += (*e as f64 - t).powi(2);
    }
    10.0 * (num.max(1e-12) / den.max(1e-12)).log10()
}

/// Niveau moyen (dB) de `x` sur les trames de 10 ms où la référence est quasi silencieuse.
fn residual_db(x: &[f32], reference: &[f32]) -> f64 {
    let hop = 480;
    let ref_peak = reference.chunks(hop).map(|c| c.iter().map(|v| v * v).sum::<f32>() / hop as f32).fold(0f32, f32::max);
    let mut e = 0f64;
    let mut n = 0;
    for (cx, cr) in x.chunks(hop).zip(reference.chunks(hop)) {
        let er = cr.iter().map(|v| v * v).sum::<f32>() / cr.len() as f32;
        if er < ref_peak * 1e-4 {
            e += cx.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / cx.len() as f64;
            n += 1;
        }
    }
    if n == 0 {
        return f64::NAN;
    }
    10.0 * (e / n as f64).max(1e-12).log10()
}

fn arg<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let lookahead: usize = arg(&args, "--lookahead").map(|v| v.parse().unwrap()).unwrap_or(15);
    match args.get(1).map(|s| s.as_str()) {
        Some("process") => {
            let input = read_mono(&args[2]);
            let mode = arg(&args, "--mode").unwrap_or("guard");
            let r = run(&input, mode, lookahead);
            write_mono(&args[3], &r.out);
            println!("mode {mode} : RTF {:.3}, pire trame {:.1} ms, latence {:.1} ms", r.rtf, r.worst_ms, r.latency as f32 / 48.0);
            if let Some(csv) = arg(&args, "--csv") {
                let mut s = String::from("t,vad,gain,open,in_db,out_db,spk,who,heard\n");
                for (i, st) in r.stats.iter().enumerate() {
                    s += &format!("{:.2},{:.3},{:.3},{},{:.1},{:.1},{:.3},{},{}\n", i as f32 * 0.01, st.vad, st.gain, st.open as u8, st.in_db, st.out_db, st.spk_score, st.who as u8, r.heard[i]);
                }
                std::fs::write(csv, s).unwrap();
            }
        }
        Some("enroll") => {
            let x = read_mono(&args[2]);
            match nc_core::enroll_profile(&x).expect("empreinte") {
                Some(p) => {
                    std::fs::write(&args[3], nc_core::speaker::write_print(&p.print)).unwrap();
                    println!("empreinte : {} tranches de 1 s de voix -> {} ; seuils calibrés --me {:.3} --other {:.3}", p.slices, args[3], p.me, p.other);
                }
                None => eprintln!("pas assez de voix dans {}", args[2]),
            }
        }
        Some("eval") => {
            let clean = read_mono(&args[2]);
            let mut noise = read_mono(&args[3]);
            let snr: f32 = arg(&args, "--snr").map(|v| v.parse().unwrap()).unwrap_or(0.0);
            while noise.len() < clean.len() {
                noise.extend_from_within(..);
            }
            noise.truncate(clean.len());
            let pc = clean.iter().map(|v| v * v).sum::<f32>();
            let pn = noise.iter().map(|v| v * v).sum::<f32>().max(1e-12);
            let k = (pc / pn / 10f32.powf(snr / 10.0)).sqrt();
            let mut mix: Vec<f32> = clean.iter().zip(&noise).map(|(c, n)| c + k * n).collect();
            let peak = mix.iter().fold(0f32, |m, v| m.max(v.abs()));
            let norm = if peak > 0.95 { 0.95 / peak } else { 1.0 };
            mix.iter_mut().for_each(|v| *v *= norm);
            let clean: Vec<f32> = clean.iter().map(|v| v * norm).collect();
            let out_dir = arg(&args, "--out");
            if let Some(d) = out_dir {
                std::fs::create_dir_all(d).unwrap();
                write_mono(&format!("{d}/mix.wav"), &mix);
            }
            println!("SNR d'entrée {snr} dB, {:.1} s", clean.len() as f32 / 48000.0);
            println!("{:<6} {:>9} {:>11} {:>7} {:>10}", "mode", "SI-SDR", "résidu dB", "RTF", "latence");
            for mode in ["raw", "guard"] {
                let r = run(&mix, mode, lookahead);
                println!(
                    "{:<6} {:>8.2}  {:>10.1} {:>7.3} {:>7.1} ms",
                    mode,
                    si_sdr(&r.out, &clean),
                    residual_db(&r.out, &clean),
                    r.rtf,
                    r.latency as f32 / 48.0
                );
                if let Some(d) = out_dir {
                    write_mono(&format!("{d}/{mode}.wav"), &r.out);
                }
            }
        }
        _ => eprintln!("usage : nc-cli process <in.wav> <out.wav> [--mode raw|guard] [--voice empreinte.bin]... [--toi toi.onnx]... [--cut n]... [--loose] [--me 0.38] [--other 0.28] [--lookahead N] [--csv f] [--threshold p]\n        nc-cli enroll <ta_voix.wav> <empreinte.bin>\n        nc-cli eval <propre.wav> <bruit.wav> [--snr dB] [--out dossier]"),
    }
}
