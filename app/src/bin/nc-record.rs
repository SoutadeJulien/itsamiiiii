//! Enregistre en même temps le micro et ce qui part vers les enceintes (capture « loopback »),
//! en WASAPI direct (cpal perd ~1-3 % des échantillons de la Focusrite), pour tester l'annulation
//! d'écho hors ligne.
//!     nc-record [secondes] [dossier]
//! Écrit micro.wav (canal le plus fort) et enceintes.wav. La capture loopback ne livre rien quand
//! rien ne joue : les trous sont comblés de silence d'après l'heure.
use std::time::{Duration, Instant};
use wasapi::*;

fn capture(dir: Direction, secs: f32, t0: Instant, fill_gaps: bool) -> std::thread::JoinHandle<(Vec<Vec<f32>>, String)> {
    std::thread::spawn(move || {
        initialize_mta().ok().unwrap();
        let dev = get_default_device(&dir).unwrap();
        let name = dev.get_friendlyname().unwrap();
        let mut ac = dev.get_iaudioclient().unwrap();
        let fmt = ac.get_mixformat().unwrap();
        assert_eq!(fmt.get_samplespersec(), 48000, "{name} : 48 kHz attendu");
        let ch = fmt.get_nchannels() as usize;
        let bpf = fmt.get_blockalign() as usize;
        let mode = StreamMode::EventsShared { autoconvert: false, buffer_duration_hns: 1_000_000 };
        ac.initialize_client(&fmt, &Direction::Capture, &mode).unwrap();
        let ev = ac.set_get_eventhandle().unwrap();
        let cc = ac.get_audiocaptureclient().unwrap();
        ac.start_stream().unwrap();
        let mut raw = vec![0u8; bpf * 48000];
        let mut out = vec![Vec::<f32>::new(); ch];
        let end = t0 + Duration::from_secs_f32(secs);
        while Instant::now() < end {
            if ev.wait_for_event(20).is_err() {
                if fill_gaps {
                    let at = (t0.elapsed().as_secs_f64() * 48000.0) as usize;
                    if at > out[0].len() + 960 {
                        out.iter_mut().for_each(|c| c.resize(at - 480, 0.0));
                    }
                }
                continue;
            }
            while let Some(p) = cc.get_next_packet_size().unwrap() {
                if p == 0 {
                    break;
                }
                let (got, _) = cc.read_from_device(&mut raw[..p as usize * bpf]).unwrap();
                for f in raw[..got as usize * bpf].chunks(bpf) {
                    for (c, o) in out.iter_mut().enumerate() {
                        let k = c * 4;
                        o.push(f32::from_le_bytes([f[k], f[k + 1], f[k + 2], f[k + 3]]));
                    }
                }
            }
        }
        ac.stop_stream().ok();
        (out, name)
    })
}

fn write(p: &str, v: &[f32]) {
    let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(p, spec).unwrap();
    v.iter().for_each(|x| w.write_sample(*x).unwrap());
    w.finalize().unwrap();
    println!("{p} : {:.1} s", v.len() as f32 / 48000.0);
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let secs: f32 = a.get(1).map(|s| s.parse().unwrap()).unwrap_or(30.0);
    let dir = a.get(2).cloned().unwrap_or_else(|| ".".into());
    let t0 = Instant::now();
    let m = capture(Direction::Capture, secs, t0, false);
    let l = capture(Direction::Render, secs, t0, true);
    println!("enregistrement {secs} s…");
    let (m, mn) = m.join().unwrap();
    let (l, ln) = l.join().unwrap();
    println!("micro : {mn} / enceintes : {ln}");
    let e = |c: &Vec<f32>| c.iter().map(|x| x * x).sum::<f32>();
    let best = m.iter().max_by(|a, b| e(a).partial_cmp(&e(b)).unwrap()).unwrap();
    write(&format!("{dir}/micro.wav"), best);
    let mono: Vec<f32> = (0..l[0].len()).map(|i| l.iter().map(|c| c[i]).sum::<f32>() / l.len() as f32).collect();
    write(&format!("{dir}/enceintes.wav"), &mono);
}
