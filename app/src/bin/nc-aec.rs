//! Annulation d'écho hors ligne (AEC3 de WebRTC, via sonora).
//!     nc-aec <micro.wav> <enceintes.wav> <sortie.wav> [canal micro, défaut : le plus fort]
use sonora::config::EchoCanceller;
use sonora::{AudioProcessing, Config, StreamConfig};

fn read(p: &str) -> (Vec<Vec<f32>>, u32) {
    let mut r = hound::WavReader::open(p).expect(p);
    let s = r.spec();
    let ch = s.channels as usize;
    let v: Vec<f32> = match s.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|x| x.unwrap()).collect(),
        hound::SampleFormat::Int => r.samples::<i32>().map(|x| x.unwrap() as f32 / (1u32 << (s.bits_per_sample - 1)) as f32).collect(),
    };
    let mut out = vec![Vec::with_capacity(v.len() / ch); ch];
    for f in v.chunks(ch) {
        for (c, x) in f.iter().enumerate() {
            out[c].push(*x);
        }
    }
    (out, s.sample_rate)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (mic, sr) = read(&a[1]);
    let (spk, sr2) = read(&a[2]);
    assert_eq!((sr, sr2), (48000, 48000), "48 kHz attendu");
    let c = a.get(4).map(|s| s.parse().unwrap()).unwrap_or_else(|| {
        (0..mic.len()).max_by(|&i, &j| {
            let e = |k: usize| mic[k].iter().map(|x| x * x).sum::<f32>();
            e(i).partial_cmp(&e(j)).unwrap()
        }).unwrap()
    });
    let mic = &mic[c];
    let spk: Vec<f32> = (0..spk[0].len()).map(|i| spk.iter().map(|ch| ch[i]).sum::<f32>() / spk.len() as f32).collect();
    let config = Config { echo_canceller: Some(EchoCanceller::default()), ..Default::default() };
    // préréglage de l'étage de suppression (NC_AEC=defaut|doux|tres-doux|...)
    let preset = std::env::var("NC_AEC").unwrap_or_else(|_| "defaut".into());
    let mut ec = sonora::config::EchoCanceller3Config::default();
    let k: f32 = match preset.as_str() { "doux" => 2.0, "tres-doux" => 4.0, "extreme" => 10.0, "lineaire" => 1000.0, _ => 1.0 };
    if k > 1.0 {
        for t in [&mut ec.suppressor.normal_tuning, &mut ec.suppressor.nearend_tuning] {
            for m in [&mut t.mask_lf, &mut t.mask_hf] {
                m.enr_transparent *= k;
                m.enr_suppress *= k;
                m.emr_transparent *= k;
            }
        }
        ec.ep_strength.default_gain = 1.0 / k.sqrt();
        let d = &mut ec.suppressor.dominant_nearend_detection;
        d.snr_threshold = 30.0 / k;
        d.trigger_threshold = (12.0 / k.sqrt()) as i32;
        d.hold_duration = 100;
    }
    // longueur du filtre linéaire (blocs de 4 ms) : la traîne de réverbération de la pièce
    if let Ok(n) = std::env::var("NC_AEC_LEN") {
        let n: usize = n.parse().unwrap();
        ec.filter.refined.length_blocks = n;
        ec.filter.coarse.length_blocks = n;
        ec.filter.refined_initial.length_blocks = n;
        ec.filter.coarse_initial.length_blocks = n;
        eprintln!("filtre {} ms", n * 4);
    }
    eprintln!("préréglage {preset}");
    let mut apm = AudioProcessing::builder()
        .config(config)
        .echo_canceller3_config(ec)
        .capture_config(StreamConfig::new(48000, 1))
        .render_config(StreamConfig::new(48000, 1))
        .build();
    let mut out = Vec::with_capacity(mic.len());
    let mut buf = vec![0.0f32; 480];
    let mut rbuf = vec![0.0f32; 480];
    let t0 = std::time::Instant::now();
    for (i, m) in mic.chunks(480).enumerate() {
        let mut r = [0.0f32; 480];
        if let Some(s) = spk.get(i * 480..(i + 1) * 480) {
            r.copy_from_slice(s);
        }
        apm.process_render_f32(&[&r], &mut [&mut rbuf]).unwrap();
        let mut f = [0.0f32; 480];
        f[..m.len()].copy_from_slice(m);
        apm.process_capture_f32(&[&f], &mut [&mut buf]).unwrap();
        out.extend_from_slice(&buf[..m.len()]);
        if i % 200 == 199 {
            let st = apm.statistics();
            eprintln!("{:4.0} s : ERL {:?} ERLE {:?} délai {:?} ms, divergent {:?}", (i + 1) as f32 / 100.0,
                st.echo_return_loss.map(|v| v.round()), st.echo_return_loss_enhancement.map(|v| v.round()), st.delay_ms, st.divergent_filter_fraction);
        }
    }
    // aigus : l'AEC3 les ternit (-5 dB à 12-16 kHz, -17 dB au-delà) et l'écho des enceintes y est
    // négligeable : au-dessus de 10 kHz on reprend le micro (filtres complémentaires à phase linéaire)
    if std::env::var("NC_AIGUS").map(|v| v != "0").unwrap_or(true) {
        const AEC_DELAY: usize = 562; // retard de la sortie AEC3 (bancs de filtres)
        const N: usize = 255;
        let fc = 10_000.0 / 48_000.0;
        let lp: Vec<f32> = (0..N)
            .map(|i| {
                let k = i as f32 - (N / 2) as f32;
                let s = if k == 0.0 { 2.0 * fc } else { (2.0 * std::f32::consts::PI * fc * k).sin() / (std::f32::consts::PI * k) };
                s * (0.42 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (N - 1) as f32).cos() + 0.08 * (4.0 * std::f32::consts::PI * i as f32 / (N - 1) as f32).cos())
            })
            .collect();
        let fir = |x: &[f32], n: usize| -> f32 { lp.iter().enumerate().map(|(i, h)| h * x.get((n + N).wrapping_sub(i + N)).copied().filter(|_| n >= i).unwrap_or(0.0)).sum() };
        let micd: Vec<f32> = (0..out.len()).map(|n| if n >= AEC_DELAY { mic[n - AEC_DELAY] } else { 0.0 }).collect();
        out = (0..out.len())
            .map(|n| {
                let d = n.saturating_sub(N / 2);
                fir(&out, n) + if n >= N / 2 { micd[d] } else { 0.0 } - fir(&micd, n)
            })
            .collect();
        eprintln!("aigus > 10 kHz repris du micro");
    }
    let el = t0.elapsed().as_secs_f64();
    eprintln!("canal micro {c}, RTF {:.3}", el / (mic.len() as f64 / 48000.0));
    let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(&a[3], spec).unwrap();
    for v in out {
        w.write_sample(v).unwrap();
    }
    w.finalize().unwrap();
}
