//! Essai de « Améliorer la reconnaissance » sans panneau : nc-affiner
//! (mêmes dossiers que l'appli ; APPDATA / LOCALAPPDATA peuvent être redirigés pour un essai).
use nc_app::trainer::Trainer;

fn main() {
    let t = Trainer::default();
    t.start(1);
    let mut last = String::new();
    loop {
        std::thread::sleep(std::time::Duration::from_millis(500));
        let p = t.state.lock().unwrap().clone();
        let line = format!("{}{}", p.step, p.frac.map(|f| format!(" {:.0} %", f * 100.0)).unwrap_or_default());
        if line != last {
            println!("{line}");
            last = line;
        }
        if let Some(r) = p.done {
            println!("{r:?}");
            break;
        }
    }
}
