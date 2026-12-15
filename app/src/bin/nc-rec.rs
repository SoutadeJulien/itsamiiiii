//! Essai du câble virtuel, comme le ferait Discord (WASAPI partagé) :
//!     nc-rec <secondes> <morceau du nom de l'entrée> <sortie.wav> [fichier à jouer] [morceau du nom de la sortie]
use wasapi::*;

fn find(dir: Direction, part: &str) -> Device {
    let c = DeviceCollection::new(&dir).unwrap();
    for i in 0..c.get_nbr_devices().unwrap() {
        let d = c.get_device_at_index(i).unwrap();
        if d.get_friendlyname().unwrap_or_default().to_lowercase().contains(&part.to_lowercase()) {
            return d;
        }
    }
    panic!("introuvable : {part}");
}

fn open(dev: &Device, dir: Direction) -> (AudioClient, Handle, usize) {
    let mut client = dev.get_iaudioclient().unwrap();
    let ch = client.get_mixformat().unwrap().get_nchannels() as usize;
    let fmt = WaveFormat::new(32, 32, &SampleType::Float, 48000, ch, None);
    let mode = StreamMode::EventsShared { autoconvert: true, buffer_duration_hns: 400_000 };
    client.initialize_client(&fmt, &dir, &mode).unwrap();
    let ev = client.set_get_eventhandle().unwrap();
    (client, ev, ch)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let secs: f64 = a[1].parse().unwrap();
    if let (Some(file), Some(out)) = (a.get(4).cloned(), a.get(5).cloned()) {
        std::thread::spawn(move || {
            initialize_mta().ok().unwrap();
            let mut r = hound::WavReader::open(&file).unwrap();
            let ch_in = r.spec().channels as usize;
            let src: Vec<f32> = r.samples::<f32>().map(|x| x.unwrap()).collect::<Vec<_>>().chunks(ch_in).map(|f| f[0]).collect();
            let (client, ev, ch) = open(&find(Direction::Render, &out), Direction::Render);
            let rc = client.get_audiorenderclient().unwrap();
            client.start_stream().unwrap();
            let mut pos = 0;
            while pos < src.len() {
                if ev.wait_for_event(200).is_err() {
                    continue;
                }
                let n = (client.get_available_space_in_frames().unwrap() as usize).min(src.len() - pos);
                let mut raw = Vec::with_capacity(n * 4 * ch);
                for x in &src[pos..pos + n] {
                    for _ in 0..ch {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                }
                rc.write_to_device(n, &raw, None).unwrap();
                pos += n;
            }
        });
    }
    initialize_mta().ok().unwrap();
    let (client, ev, ch) = open(&find(Direction::Capture, &a[2]), Direction::Capture);
    let cc = client.get_audiocaptureclient().unwrap();
    let bpf = 4 * ch;
    let mut raw = vec![0u8; bpf * 48000];
    let mut out: Vec<f32> = Vec::new();
    let (mut flags_glitch, mut silent) = (0, 0);
    client.start_stream().unwrap();
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < secs {
        if ev.wait_for_event(200).is_err() {
            continue;
        }
        while let Some(p) = cc.get_next_packet_size().unwrap() {
            if p == 0 {
                break;
            }
            let (got, info) = cc.read_from_device(&mut raw[..p as usize * bpf]).unwrap();
            if info.flags.data_discontinuity {
                flags_glitch += 1;
            }
            if info.flags.silent {
                silent += 1;
            }
            out.extend(raw[..got as usize * bpf].chunks(bpf).map(|f| f32::from_le_bytes([f[0], f[1], f[2], f[3]])));
        }
    }
    eprintln!("{} échantillons ({:.0}/s), discontinuités signalées {flags_glitch}, paquets muets {silent}", out.len(), out.len() as f64 / secs);
    let spec = hound::WavSpec { channels: 1, sample_rate: 48000, bits_per_sample: 32, sample_format: hound::SampleFormat::Float };
    let mut w = hound::WavWriter::create(&a[3], spec).unwrap();
    for v in out {
        w.write_sample(v).unwrap();
    }
    w.finalize().unwrap();
}
