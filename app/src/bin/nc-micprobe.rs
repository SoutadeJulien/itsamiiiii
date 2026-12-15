//! Mesure le débit réel du micro par défaut via WASAPI direct (échantillons reçus / temps, discontinuités).
use wasapi::*;
fn main() {
    initialize_mta().ok().unwrap();
    let dev = get_default_device(&Direction::Capture).unwrap();
    println!("{}", dev.get_friendlyname().unwrap());
    let mut ac = dev.get_iaudioclient().unwrap();
    let fmt = ac.get_mixformat().unwrap();
    println!("format : {} Hz, {} canaux, {} bits", fmt.get_samplespersec(), fmt.get_nchannels(), fmt.get_bitspersample());
    let bpf = fmt.get_blockalign() as usize;
    let mode = StreamMode::EventsShared { autoconvert: false, buffer_duration_hns: 1_000_000 };
    ac.initialize_client(&fmt, &Direction::Capture, &mode).unwrap();
    let ev = ac.set_get_eventhandle().unwrap();
    let cc = ac.get_audiocaptureclient().unwrap();
    ac.start_stream().unwrap();
    let mut buf = vec![0u8; bpf * 48000];
    let (mut n, mut disc, mut t0) = (0usize, 0usize, None);
    let end = std::time::Instant::now() + std::time::Duration::from_secs(7);
    while std::time::Instant::now() < end {
        ev.wait_for_event(1000).unwrap();
        while let Some(p) = cc.get_next_packet_size().unwrap() {
            if p == 0 { break; }
            let (got, info) = cc.read_from_device(&mut buf[..p as usize * bpf]).unwrap();
            if info.flags.data_discontinuity { disc += 1; }
            if t0.is_none() { t0 = Some(std::time::Instant::now()); n = 0; } else { n += got as usize; }
        }
    }
    let el = t0.unwrap().elapsed().as_secs_f64();
    println!("WASAPI direct : {:.0} éch/s, {disc} discontinuités", n as f64 / el);
}
