//! Autotest de l'écho : joue un son connu sur les enceintes par défaut et enregistre en même temps
//! le micro et la capture « loopback », en notant la date de capture de chaque paquet.
//!     nc-echotest <son.wav (48 kHz)> <dossier> [secondes]
//! Écrit micro.wav (canal le plus fort), loopback.wav, joue.wav et paquets.csv (flux, date, échantillons).
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::{Arc, Mutex};
use wasapi::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut r = hound::WavReader::open(&a[1]).unwrap();
    let spec = r.spec();
    let src: Vec<f32> = r.samples::<f32>().map(|x| x.unwrap()).collect::<Vec<_>>().chunks(spec.channels as usize).map(|f| f[0]).collect();
    let dir = &a[2];
    let secs: f32 = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(15.0);
    let n = ((secs * 48000.0) as usize).min(src.len());
    let src = Arc::new(src[..n].to_vec());
    let host = cpal::default_host();
    let spk = host.default_output_device().unwrap();
    let mic = host.default_input_device().unwrap();
    println!("micro {} / enceintes {}", mic.name().unwrap(), spk.name().unwrap());
    let log = Arc::new(Mutex::new(Vec::<(u8, f64, usize)>::new()));
    let t0 = std::time::Instant::now();
    let mk = |dev: &cpal::Device, cfg: cpal::SupportedStreamConfig, id: u8| {
        let ch = cfg.channels() as usize;
        let buf = Arc::new(Mutex::new(Vec::<Vec<f32>>::new()));
        let (b, l) = (buf.clone(), log.clone());
        let st = dev
            .build_input_stream(
                &cfg.config(),
                move |d: &[f32], info: &cpal::InputCallbackInfo| {
                    let ts = info.timestamp();
                    let cap = ts.callback.duration_since(&ts.capture).map(|x| x.as_secs_f64()).unwrap_or(0.0);
                    let t = t0.elapsed().as_secs_f64() - cap;
                    l.lock().unwrap().push((id, t, d.len() / ch));
                    let mut b = b.lock().unwrap();
                    if b.is_empty() {
                        b.resize(ch, Vec::new());
                    }
                    for f in d.chunks(ch) {
                        for (c, x) in f.iter().enumerate() {
                            b[c].push(*x);
                        }
                    }
                },
                |e| eprintln!("{e}"),
                None,
            )
            .unwrap();
        (st, buf)
    };
    // micro et loopback : WASAPI direct (cpal perd des échantillons sur la Focusrite)
    let cap = |dir: Direction, id: u8| {
        let buf = Arc::new(Mutex::new(Vec::<Vec<f32>>::new()));
        let (b, l) = (buf.clone(), log.clone());
        std::thread::spawn(move || {
            initialize_mta().ok().unwrap();
            let dev = get_default_device(&dir).unwrap();
            let mut ac = dev.get_iaudioclient().unwrap();
            let fmt = ac.get_mixformat().unwrap();
            let ch = fmt.get_nchannels() as usize;
            let bpf = fmt.get_blockalign() as usize;
            let mode = StreamMode::EventsShared { autoconvert: false, buffer_duration_hns: 1_000_000 };
            ac.initialize_client(&fmt, &Direction::Capture, &mode).unwrap();
            let ev = ac.set_get_eventhandle().unwrap();
            let cc = ac.get_audiocaptureclient().unwrap();
            ac.start_stream().unwrap();
            let mut raw = vec![0u8; bpf * 48000];
            let end = std::time::Instant::now() + std::time::Duration::from_secs_f32(secs + 2.0);
            while std::time::Instant::now() < end {
                if ev.wait_for_event(100).is_err() { continue; }
                while let Some(p) = cc.get_next_packet_size().unwrap() {
                    if p == 0 { break; }
                    let (got, info) = cc.read_from_device(&mut raw[..p as usize * bpf]).unwrap();
                    l.lock().unwrap().push((id, t0.elapsed().as_secs_f64(), got as usize + if info.flags.data_discontinuity { 1_000_000 } else { 0 }));
                    let mut b = b.lock().unwrap();
                    if b.is_empty() { b.resize(ch, Vec::new()); }
                    for f in raw[..got as usize * bpf].chunks(bpf) {
                        for c in 0..ch {
                            let o = c * 4;
                            b[c].push(f32::from_le_bytes([f[o], f[o + 1], f[o + 2], f[o + 3]]));
                        }
                    }
                }
            }
        });
        buf
    };
    let b_mic = cap(Direction::Capture, 0);
    let b_lb = cap(Direction::Render, 1);
    let _ = (&mk, &mic);
    let ocfg = spk.default_output_config().unwrap();
    let och = ocfg.channels() as usize;
    let pos = Arc::new(Mutex::new(0usize));
    let (p, s, l) = (pos.clone(), src.clone(), log.clone());
    let s_out = spk
        .build_output_stream(
            &ocfg.config(),
            move |d: &mut [f32], info: &cpal::OutputCallbackInfo| {
                let ts = info.timestamp();
                let ahead = ts.playback.duration_since(&ts.callback).map(|x| x.as_secs_f64()).unwrap_or(0.0);
                l.lock().unwrap().push((2, t0.elapsed().as_secs_f64() + ahead, d.len() / och));
                let mut p = p.lock().unwrap();
                for f in d.chunks_mut(och) {
                    let v = s.get(*p).copied().unwrap_or(0.0) * 0.5;
                    f.iter_mut().for_each(|x| *x = v);
                    *p += 1;
                }
            },
            |e| eprintln!("{e}"),
            None,
        )
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(500));
    s_out.play().unwrap();
    std::thread::sleep(std::time::Duration::from_secs_f32(secs + 1.0));
    drop(s_out);
    std::thread::sleep(std::time::Duration::from_millis(1200));
    let w = |name: &str, v: &[f32]| {
        let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
        let mut w = hound::WavWriter::create(format!("{dir}/{name}"), spec).unwrap();
        v.iter().for_each(|x| w.write_sample(*x).unwrap());
        w.finalize().unwrap();
    };
    let m = b_mic.lock().unwrap();
    let c = (0..m.len()).max_by(|&i, &j| m[i].iter().map(|x| x * x).sum::<f32>().partial_cmp(&m[j].iter().map(|x| x * x).sum::<f32>()).unwrap()).unwrap();
    w("micro.wav", &m[c]);
    let lb = b_lb.lock().unwrap();
    w("loopback.wav", &lb.first().cloned().unwrap_or_default());
    w("joue.wav", &src);
    let mut f = String::from("flux,t,n\n");
    for (id, t, n) in log.lock().unwrap().iter() {
        f += &format!("{},{:.6},{}\n", ["micro", "loopback", "sortie"][*id as usize], t, n);
    }
    std::fs::write(format!("{dir}/paquets.csv"), f).unwrap();
    println!("ok");
}
