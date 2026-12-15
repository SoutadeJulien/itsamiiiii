//! noiseCanceller : micro virtuel, ta voix seule. Icône près de l'horloge + panneau de réglages.
#![windows_subsystem = "windows"]

use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;
use nc_app::engine::{list_devices, Engine, Shared};
use nc_app::i18n::{set_language, t};
use nc_app::tf;
use nc_app::profile;
use nc_app::trainer::Trainer;
use nc_app::settings::{set_autostart, Settings};
use tray_icon::menu::{CheckMenuItem, Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{MouseButton, MouseButtonState, TrayIcon, TrayIconBuilder, TrayIconEvent};
use wasapi::Direction;

/// Fait tourner le moteur ; le redémarre quand les périphériques ou l'avance changent, ou après une panne.
struct Supervisor {
    want: Settings,
    restart: bool,
}

fn supervise(sup: Arc<Mutex<Supervisor>>, shared: Arc<Shared>) {
    std::thread::spawn(move || {
        let mut engine: Option<Engine> = None;
        let mut died_at: Option<Instant> = None;
        let mut stable = 0;
        loop {
            let (restart, want) = {
                let mut s = sup.lock().unwrap();
                (std::mem::take(&mut s.restart), s.want.clone())
            };
            let dead = engine.as_ref().is_some_and(|e| !e.alive());
            if dead && died_at.is_none() {
                died_at = Some(Instant::now());
            }
            let retry = died_at.is_some_and(|t| t.elapsed() > Duration::from_secs(3));
            if restart || retry || engine.is_none() {
                if let Some(e) = engine.take() {
                    let msg = shared.status.lock().unwrap().clone();
                    e.stop();
                    if dead {
                        *shared.status.lock().unwrap() = msg;
                    }
                }
                engine = Some(Engine::start(&want, shared.clone()));
                died_at = None;
            }
            // retient le retard d'écho mesuré (stable depuis ~3 s) pour le prochain démarrage
            let d = shared.echo_delay_ms.get();
            if d.is_finite() && d > 20.0 && (d - want.echo_delay_ms as f32).abs() > 8.0 {
                stable += 1;
                if stable > 10 {
                    let mut s = sup.lock().unwrap();
                    s.want.echo_delay_ms = d as u32;
                    s.want.save();
                    stable = 0;
                }
            } else {
                stable = 0;
            }
            std::thread::sleep(Duration::from_millis(300));
        }
    });
}

enum UiEvent {
    Show,
    Toggle,
    Quit,
}

fn icon_rgba(on: bool) -> (Vec<u8>, u32) {
    // pastille ronde (verte si actif, grise sinon) avec un micro blanc
    let n = 32u32;
    let mut px = vec![0u8; (n * n * 4) as usize];
    let bg = if on { [46, 160, 90] } else { [120, 120, 120] };
    for y in 0..n {
        for x in 0..n {
            let (fx, fy) = (x as f32 + 0.5 - 16.0, y as f32 + 0.5 - 16.0);
            let r = (fx * fx + fy * fy).sqrt();
            let i = ((y * n + x) * 4) as usize;
            if r > 15.5 {
                continue;
            }
            let a = ((15.5 - r).min(1.0) * 255.0) as u8;
            // capsule du micro
            let cap = fx.abs() <= 4.0 && (8.0..=18.0).contains(&(y as f32)) || (fx * fx + (fy + 8.0).powi(2)).sqrt() <= 4.0;
            let arc = {
                let d = (fx * fx + (fy - 2.0).powi(2)).sqrt();
                (6.5..=8.0).contains(&d) && fy >= 2.0
            };
            let stand = fx.abs() <= 0.9 && (y as f32) >= 25.0 && (y as f32) <= 27.0;
            let c = if cap || arc || stand { [255, 255, 255] } else { bg };
            px[i..i + 4].copy_from_slice(&[c[0], c[1], c[2], a]);
        }
    }
    (px, n)
}

fn tray_icon(on: bool) -> tray_icon::Icon {
    let (px, n) = icon_rgba(on);
    tray_icon::Icon::from_rgba(px, n, n).unwrap()
}

/// Inscription de ta voix (lecture d'un texte au micro).
enum Enroll {
    Idle,
    Recording(Instant),
    Computing(Receiver<Result<profile::Profile, String>>),
}

/// Durée de lecture visée, et minimum avant de pouvoir terminer.
const ENROLL_TARGET: f32 = 120.0;
const ENROLL_MIN: f32 = 45.0;

struct App {
    settings: Settings,
    enroll: Enroll,
    /// Dernière hauteur de fenêtre demandée (pour ne la réajuster que quand le contenu change).
    fit_h: f32,
    /// Niveaux affichés (micro, enceintes, sortie), lissés pour que les jauges ne scintillent pas.
    levels: [f32; 3],
    /// Dernier message de l'inscription (réussite ou erreur), et description de ta voix.
    enroll_msg: String,
    voice_desc: String,
    trainer: Trainer,
    shared: Arc<Shared>,
    sup: Arc<Mutex<Supervisor>>,
    events: Receiver<UiEvent>,
    tray: TrayIcon,
    open_item: MenuItem,
    toggle_item: CheckMenuItem,
    quit_item: MenuItem,
    mics: Vec<(String, String)>,
    outs: Vec<(String, String)>,
    shown_on: bool,
}

impl App {
    fn changed(&mut self, restart: bool) {
        self.settings.echo_delay_ms = self.sup.lock().unwrap().want.echo_delay_ms;
        self.settings.save();
        self.shared.apply(&self.settings);
        let mut s = self.sup.lock().unwrap();
        s.want = self.settings.clone();
        s.restart |= restart;
    }

    fn start_enroll(&mut self) {
        *self.shared.recording.lock().unwrap() = Some(Vec::new());
        self.enroll = Enroll::Recording(Instant::now());
        self.enroll_msg.clear();
    }

    fn finish_enroll(&mut self, keep: bool) {
        let rec = self.shared.recording.lock().unwrap().take().unwrap_or_default();
        if !keep {
            self.enroll = Enroll::Idle;
            return;
        }
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(profile::enroll(&rec));
        });
        self.enroll = Enroll::Computing(rx);
    }

    /// Panneau d'inscription : texte à lire, temps, niveau du micro.
    fn enroll_ui(&mut self, ui: &mut egui::Ui, t0: Instant) {
        let el = t0.elapsed().as_secs_f32();
        ui.heading(t("Learning your voice", "Apprendre ta voix"));
        ui.label(t(
            "Read this text aloud, normally, at your usual distance from the microphone. Avoid music and other voices while recording.",
            "Lis ce texte à voix haute, normalement, à ta distance habituelle du micro. Évite la musique et les autres voix pendant l'enregistrement.",
        ));
        let mic = self.level(ui, 0, self.shared.mic_db.get());
        meter(ui, t("Microphone", "Micro"), mic, MIC);
        ui.add(egui::ProgressBar::new((el / ENROLL_TARGET).min(1.0)).text(format!("{:.0} s / {:.0} s", el, ENROLL_TARGET)));
        egui::ScrollArea::vertical().max_height(ui.available_height() - 40.0).show(ui, |ui| {
            ui.label(egui::RichText::new(profile::reading()).size(15.0));
        });
        ui.horizontal(|ui| {
            if ui.add_enabled(el >= ENROLL_MIN, egui::Button::new(t("Finish", "Terminer"))).clicked() || el >= ENROLL_TARGET + 30.0 {
                self.finish_enroll(true);
            }
            if ui.button(t("Cancel", "Annuler")).clicked() {
                self.finish_enroll(false);
            }
            if el < ENROLL_MIN {
                ui.small(tf!("at least {:.0} s more", "encore {:.0} s au minimum", ENROLL_MIN - el));
            }
        });
    }

    /// Change la langue de l'interface (et de l'icône, du titre, des messages).
    fn set_lang(&mut self, ctx: &egui::Context, code: &str) {
        self.settings.language = code.into();
        set_language(code);
        self.changed(false);
        self.voice_desc = profile::describe();
        self.enroll_msg.clear();
        self.open_item.set_text(t("Open the panel", "Ouvrir le panneau"));
        self.toggle_item.set_text(t("Active", "Actif"));
        self.quit_item.set_text(t("Quit", "Quitter"));
        let _ = self.tray.set_tooltip(Some(title()));
        ctx.send_viewport_cmd(egui::ViewportCommand::Title(title().into()));
    }

    fn refresh_devices(&mut self) {
        self.mics = list_devices(Direction::Capture);
        self.outs = list_devices(Direction::Render);
    }
}

fn title() -> &'static str {
    t("noiseCanceller — only your voice", "noiseCanceller — ta voix seule")
}

fn meter(ui: &mut egui::Ui, label: &str, db: f32, color: egui::Color32) {
    ui.horizontal(|ui| {
        fixed_label(ui, egui::RichText::new(label).color(MUTED));
        let frac = ((db + 70.0) / 70.0).clamp(0.0, 1.0);
        let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width() - 56.0, 6.0), egui::Sense::hover());
        let p = ui.painter();
        p.rect_filled(rect, 3.0, SURFACE);
        let mut fill = rect;
        fill.set_width(rect.width() * frac);
        p.rect_filled(fill, 3.0, color);
        let txt = if db > -99.0 { format!("{db:.0} dB") } else { "—".into() };
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(txt).small().monospace().color(MUTED));
        });
    });
}

fn device_combo(ui: &mut egui::Ui, id: &str, label: &str, value: &mut String, list: &[(String, String)], default: &str) -> bool {
    let current = list.iter().find(|(i, _)| i == value).map(|(_, n)| n.clone()).unwrap_or_else(|| default.to_string());
    let before = value.clone();
    ui.horizontal(|ui| {
        fixed_label(ui, egui::RichText::new(label).color(MUTED));
        egui::ComboBox::from_id_salt(id).width(ui.available_width() - 4.0).selected_text(current).show_ui(ui, |ui| {
            ui.selectable_value(value, String::new(), default);
            for (i, n) in list {
                ui.selectable_value(value, i.clone(), n);
            }
        });
    });
    *value != before
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        while let Ok(ev) = self.events.try_recv() {
            match ev {
                UiEvent::Show => {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
                }
                UiEvent::Toggle => {
                    self.settings.enabled = !self.settings.enabled;
                    self.changed(false);
                }
                UiEvent::Quit => {
                    self.settings.save();
                    std::process::exit(0);
                }
            }
        }
        if let Enroll::Computing(rx) = &self.enroll {
            if let Ok(r) = rx.try_recv() {
                self.enroll_msg = match r {
                    Ok(p) => {
                        self.sup.lock().unwrap().restart = true;
                        tf!(
                            "Voice recorded ({} s of speech). Recognition is on.",
                            "Voix enregistrée ({} s de parole). La reconnaissance est active.",
                            p.slices / 2 + 1
                        )
                    }
                    Err(e) => e,
                };
                self.voice_desc = profile::describe();
                self.enroll = Enroll::Idle;
            }
        }
        let done = self.trainer.state.lock().unwrap().done.take();
        if let Some(r) = done {
            self.enroll_msg = match r {
                Ok(m) => {
                    self.sup.lock().unwrap().restart = true;
                    m
                }
                Err(e) => e,
            };
            self.voice_desc = profile::describe();
        }
        if self.shown_on != self.settings.enabled {
            self.shown_on = self.settings.enabled;
            let _ = self.tray.set_icon(Some(tray_icon(self.shown_on)));
            self.toggle_item.set_checked(self.shown_on);
        }
        if ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let sh = self.shared.clone();
        ui.ctx().request_repaint_after(Duration::from_millis(33));
        let frame = egui::Frame::new().fill(BG).inner_margin(egui::Margin::symmetric(18, MARGIN_Y));
        egui::CentralPanel::default().frame(frame).show(ui, |ui| {
            if let Enroll::Recording(t0) = self.enroll {
                self.fit(ui.ctx(), ENROLL_H);
                self.enroll_ui(ui, t0);
                return;
            }
            let top = ui.max_rect().top();
            // en-tête : titre, interrupteur, état
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(t("Only your voice", "Ta voix seule")).size(20.0).color(TEXT));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if toggle(ui, &mut self.settings.enabled).changed() {
                        self.changed(false);
                    }
                    let on = self.settings.enabled;
                    ui.label(egui::RichText::new(if on { t("Active", "Actif") } else { t("Paused", "En pause") }).color(if on { ACCENT_TEXT } else { MUTED }));
                });
            });
            let status = sh.status.lock().unwrap().clone();
            if !status.is_empty() {
                let no_cable = status.contains("vb-audio.com");
                ui.label(egui::RichText::new(status).color(WARN));
                if no_cable && ui.button(t("Download VB-CABLE", "Télécharger VB-CABLE")).clicked() {
                    open_url("https://vb-audio.com/Cable/");
                }
            } else {
                let names = sh.names.lock().unwrap().clone();
                ui.label(egui::RichText::new(format!("{}  >  {}", names[0], names[2])).small().color(MUTED));
                ui.label(
                    egui::RichText::new(t(
                        "In Discord and other apps, pick \"CABLE Output\" as the microphone.",
                        "Dans Discord et ailleurs, choisis « CABLE Output » comme micro.",
                    ))
                    .small()
                    .color(MUTED),
                );
            }

            let header = ui.cursor().top() - top;
            let out = egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                let mut live = false;
                let mut restart = false;

                if self.section(ui, "levels", t("Levels", "Niveaux"), true) {
                    body(ui, |ui| {
                        let lv = [self.level(ui, 0, sh.mic_db.get()), self.level(ui, 1, sh.speakers_db.get()), self.level(ui, 2, sh.out_db.get())];
                        meter(ui, t("Microphone", "Micro"), lv[0], MIC);
                        meter(ui, t("Speakers", "Enceintes"), lv[1], SPK);
                        meter(ui, t("Output", "Sortie"), lv[2], ACCENT);
                        ui.horizontal(|ui| {
                            fixed_label(ui, "");
                            let open = sh.gate_open.load(Relaxed);
                            let mut s = if open { t("mic open", "micro ouvert") } else { t("mic closed", "micro fermé") }.to_string();
                            if self.settings.voice_gate && self.settings.only_me {
                                match sh.who.load(Relaxed) {
                                    1 => s += t(" · it's you", " · c'est toi"),
                                    2 => s += t(" · someone else", " · quelqu'un d'autre"),
                                    _ => {}
                                }
                            }
                            ui.label(egui::RichText::new(s).small().color(if open { ACCENT_TEXT } else { MUTED }));
                        });
                    });
                }

                if self.section(ui, "voice", t("Your voice", "Ta voix"), true) {
                    body(ui, |ui| self.voice_ui(ui, &sh));
                }

                if self.section(ui, "processing", t("Processing", "Traitements"), true) {
                    body(ui, |ui| {
                        live |= ui.checkbox(&mut self.settings.echo, t("Speaker echo cancellation", "Annulation d'écho des enceintes")).changed();
                        live |= ui.checkbox(&mut self.settings.voice_gate, t("Voice filter: cuts everything but speech", "Filtre de voix : coupe tout sauf la parole")).changed();
                        ui.add_enabled_ui(self.settings.voice_gate, |ui| {
                            ui.indent("toi", |ui| {
                                live |= ui.checkbox(&mut self.settings.only_me, t("Only your voice (cuts other voices)", "Seulement ta voix (coupe les autres voix)")).changed();
                            });
                        });
                    });
                }

                if self.section(ui, "devices", t("Devices", "Périphériques"), false) {
                    body(ui, |ui| {
                        restart |= device_combo(ui, "mic", t("Microphone", "Micro"), &mut self.settings.mic, &self.mics, t("Windows default microphone", "Micro par défaut de Windows"));
                        ui.horizontal(|ui| {
                            fixed_label(ui, egui::RichText::new(t("Input", "Entrée")).color(MUTED));
                            for c in 0..2 {
                                restart |= ui.radio_value(&mut self.settings.mic_channel, c, format!("{}", c + 1)).changed();
                            }
                        });
                        restart |= device_combo(ui, "spk", t("Speakers", "Enceintes"), &mut self.settings.speakers, &self.outs, t("Windows default output", "Sortie par défaut de Windows"));
                        restart |= device_combo(ui, "out", t("To", "Vers"), &mut self.settings.output, &self.outs, t("CABLE Input (automatic)", "CABLE Input (automatique)"));
                        ui.horizontal(|ui| {
                            fixed_label(ui, "");
                            if ui.small_button(t("Refresh the list", "Actualiser la liste")).clicked() {
                                self.refresh_devices();
                            }
                        });
                    });
                }

                if self.section(ui, "advanced", t("Advanced", "Avancé"), false) {
                    body(ui, |ui| {
                        ui.add_enabled_ui(self.settings.echo, |ui| {
                            live |= ui.checkbox(&mut self.settings.echo_network, t("Residual echo network (reverberation)", "Réseau anti-écho résiduel (réverbération)")).changed();
                        });
                        ui.add_enabled_ui(self.settings.voice_gate, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(t("Lookahead", "Avance"));
                                let r = ui.add(egui::Slider::new(&mut self.settings.lookahead_ms, 30..=500).suffix(" ms").step_by(10.0));
                                if r.drag_stopped() || (r.changed() && !r.dragged()) {
                                    restart = true;
                                }
                            });
                            ui.label(
                                egui::RichText::new(t(
                                    "More lookahead: fewer other voices leak through, but your voice arrives later.",
                                    "Plus d'avance : les autres voix fuient moins, mais ta voix arrive plus tard.",
                                ))
                                .small()
                                .color(MUTED),
                            );
                        });
                        ui.add_space(4.0);
                        if ui.checkbox(&mut self.settings.autostart, t("Start with Windows", "Lancer au démarrage de Windows")).changed() {
                            set_autostart(self.settings.autostart);
                            live = true;
                        }
                        ui.horizontal(|ui| {
                            ui.label(t("Language", "Langue"));
                            let mut lang = self.settings.language.clone();
                            ui.radio_value(&mut lang, "en".to_string(), "English");
                            ui.radio_value(&mut lang, "fr".to_string(), "Français");
                            if lang != self.settings.language {
                                self.set_lang(ui.ctx(), &lang);
                            }
                        });
                        if ui.small_button(t("Licences", "Licences")).clicked() {
                            show_licences();
                        }
                        ui.add_space(4.0);
                        let d = sh.echo_delay_ms.get();
                        ui.label(
                            egui::RichText::new(tf!(
                                "Added delay {:.0} ms · measured echo {} · CPU {:.0} % of one core · output dropouts {}",
                                "Retard ajouté {:.0} ms · écho mesuré {} · calcul {:.0} % d'un cœur · coupures de sortie {}",
                                sh.latency_ms.get(),
                                if d.is_nan() { "—".into() } else { format!("{d:.0} ms") },
                                sh.cpu.get() * 100.0,
                                sh.dropouts.load(Relaxed)
                            ))
                            .small()
                            .color(MUTED),
                        );
                    });
                }

                if live || restart {
                    self.changed(restart);
                }
            });
            // la fenêtre suit la hauteur du contenu (sections ouvertes ou fermées)
            self.fit(ui.ctx(), header + out.content_size.y + 2.0 * MARGIN_Y as f32);
        });
    }
}

impl App {
    /// Niveau lissé façon vumètre : il monte vite (50 ms) pour suivre les attaques de la voix, et
    /// redescend doucement (30 dB/s), ce qui supprime le scintillement d'une trame à l'autre.
    fn level(&mut self, ui: &egui::Ui, i: usize, db: f32) -> f32 {
        let dt = ui.input(|x| x.unstable_dt).clamp(0.0, 0.1);
        let target = if db.is_finite() { db.max(-100.0) } else { -100.0 };
        let v = &mut self.levels[i];
        if target > *v {
            *v += (target - *v) * (1.0 - (-dt / 0.05).exp());
        } else {
            *v = (*v - 30.0 * dt).max(target);
        }
        *v
    }

    /// Ajuste la hauteur de la fenêtre quand la hauteur voulue change ; la largeur reste celle de
    /// l'utilisateur, et il peut toujours la redimensionner entre deux changements.
    fn fit(&mut self, ctx: &egui::Context, h: f32) {
        let h = h.ceil().max(MIN_H);
        if (h - self.fit_h).abs() < 1.0 {
            return;
        }
        self.fit_h = h;
        let (w, max_h) = ctx.input(|i| {
            let v = i.viewport();
            (v.inner_rect.map_or(WIDTH, |r| r.width()), v.monitor_size.map_or(f32::MAX, |m| m.y - 80.0))
        });
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(w, h.min(max_h))));
    }

    /// En-tête de section repliable ; l'état ouvert/fermé est gardé dans les réglages.
    fn section(&mut self, ui: &mut egui::Ui, key: &str, title: &str, default_open: bool) -> bool {
        let mut open = *self.settings.sections.get(key).unwrap_or(&default_open);
        ui.add_space(10.0);
        let (rect, resp) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 26.0), egui::Sense::click());
        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
        let p = ui.painter();
        if resp.hovered() {
            p.rect_filled(rect, 5.0, SURFACE);
        }
        let c = egui::pos2(rect.left() + 10.0, rect.center().y);
        let v = egui::vec2;
        let pts = if open { vec![c + v(-4.0, -2.0), c + v(4.0, -2.0), c + v(0.0, 3.0)] } else { vec![c + v(-2.0, -4.0), c + v(3.0, 0.0), c + v(-2.0, 4.0)] };
        let col = if resp.hovered() { TEXT } else { MUTED };
        p.add(egui::Shape::convex_polygon(pts, col, egui::Stroke::NONE));
        p.text(egui::pos2(rect.left() + 22.0, rect.center().y), egui::Align2::LEFT_CENTER, title.to_uppercase(), egui::FontId::proportional(11.5), col);
        p.hline(rect.x_range(), rect.bottom(), egui::Stroke::new(1.0, LINE));
        if resp.clicked() {
            open = !open;
            self.settings.sections.insert(key.into(), open);
            self.settings.save();
        }
        open
    }

    /// Section « Ta voix » : état, inscription, affinage.
    fn voice_ui(&mut self, ui: &mut egui::Ui, sh: &Shared) {
        ui.label(&self.voice_desc);
        ui.horizontal(|ui| match self.enroll {
            Enroll::Computing(_) => {
                ui.spinner();
                ui.label(t("Analysing your voice…", "Analyse de ta voix…"));
            }
            _ => {
                let has = sh.voice_kind.load(Relaxed) != 0;
                let label = if has { t("Re-record my voice…", "Réenregistrer ma voix…") } else { t("Record my voice…", "Enregistrer ma voix…") };
                if ui.button(label).clicked() {
                    self.start_enroll();
                }
                if has && ui.button(t("Forget", "Oublier")).clicked() {
                    profile::forget();
                    self.voice_desc = profile::describe();
                    self.enroll_msg.clear();
                    self.sup.lock().unwrap().restart = true;
                }
            }
        });
        let tp = self.trainer.state.lock().unwrap().clone();
        if tp.running {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(&tp.step);
            });
            if let Some(f) = tp.frac {
                ui.add(egui::ProgressBar::new(f).desired_height(6.0).fill(ACCENT));
            }
            if ui.small_button(t("Cancel fine-tuning", "Annuler l'affinage")).clicked() {
                self.trainer.cancel();
            }
        } else if sh.voice_kind.load(Relaxed) != 0 && profile::has_recording() && !matches!(self.enroll, Enroll::Computing(_)) {
            ui.horizontal(|ui| {
                if ui.button(t("Improve recognition", "Améliorer la reconnaissance")).clicked() {
                    self.enroll_msg.clear();
                    self.trainer.start();
                }
                ui.label(egui::RichText::new(t("~15 min; needs internet the first time (~650 MB)", "~15 min ; internet nécessaire la 1re fois (~650 Mo)")).small().color(MUTED));
            });
        }
        if !self.enroll_msg.is_empty() {
            ui.label(egui::RichText::new(&self.enroll_msg).small().color(MUTED));
        }
    }
}

/// Contenu d'une section, aligné sous son titre.
fn body(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new().inner_margin(egui::Margin { left: 22, right: 4, top: 8, bottom: 2 }).show(ui, add);
}

/// Libellé de largeur fixe, aligné à gauche (colonne des noms).
fn fixed_label(ui: &mut egui::Ui, text: impl Into<egui::WidgetText>) {
    ui.allocate_ui_with_layout(egui::vec2(LABEL_W, 18.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_min_width(LABEL_W);
        ui.label(text);
    });
}

/// Interrupteur marche/arrêt.
fn toggle(ui: &mut egui::Ui, on: &mut bool) -> egui::Response {
    let (rect, mut resp) = ui.allocate_exact_size(egui::vec2(38.0, 20.0), egui::Sense::click());
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let how = ui.ctx().animate_bool(resp.id, *on);
    let p = ui.painter();
    p.rect_filled(rect, 10.0, if *on { ACCENT } else { TOGGLE_OFF });
    let x = egui::lerp(rect.left() + 10.0..=rect.right() - 10.0, how);
    p.circle_filled(egui::pos2(x, rect.center().y), 7.0, KNOB);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

// Palette « Prune et miel » : fond prune très foncé, texte crème rosé, accent miel, micro mauve.
const BG: egui::Color32 = egui::Color32::from_rgb(35, 28, 38);
const SURFACE: egui::Color32 = egui::Color32::from_rgb(47, 38, 51);
const LINE: egui::Color32 = egui::Color32::from_rgb(60, 49, 64);
const TEXT: egui::Color32 = egui::Color32::from_rgb(239, 228, 220);
const MUTED: egui::Color32 = egui::Color32::from_rgb(165, 146, 159);
const ACCENT: egui::Color32 = egui::Color32::from_rgb(226, 178, 96);
const ACCENT_TEXT: egui::Color32 = egui::Color32::from_rgb(226, 178, 96);
const WARN: egui::Color32 = egui::Color32::from_rgb(230, 130, 100);
const MIC: egui::Color32 = egui::Color32::from_rgb(180, 138, 168);
const SPK: egui::Color32 = egui::Color32::from_rgb(106, 88, 112);
const TOGGLE_OFF: egui::Color32 = egui::Color32::from_rgb(72, 60, 78);
const KNOB: egui::Color32 = egui::Color32::from_rgb(255, 246, 230);
const LABEL_W: f32 = 84.0;
const WIDTH: f32 = 470.0;
const MIN_H: f32 = 220.0;
const ENROLL_H: f32 = 640.0;
const MARGIN_Y: i8 = 14;

fn apply_style(ctx: &egui::Context) {
    use egui::{Color32 as C, CornerRadius, FontId, Stroke, TextStyle};
    ctx.set_theme(egui::ThemePreference::Dark);
    let mut v = egui::Visuals::dark();
    v.panel_fill = BG;
    v.window_fill = C::from_rgb(42, 34, 46);
    v.window_stroke = Stroke::new(1.0, LINE);
    v.extreme_bg_color = C::from_rgb(27, 21, 30);
    v.faint_bg_color = SURFACE;
    v.selection.bg_fill = C::from_rgb(120, 90, 60);
    v.selection.stroke = Stroke::new(1.0, KNOB);
    v.hyperlink_color = ACCENT_TEXT;
    v.slider_trailing_fill = true;
    let r = CornerRadius::same(6);
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = BG;
    w.noninteractive.weak_bg_fill = BG;
    w.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    w.inactive.bg_fill = C::from_rgb(27, 21, 30);
    w.inactive.weak_bg_fill = C::from_rgb(56, 45, 60);
    w.inactive.bg_stroke = Stroke::new(1.0, LINE);
    w.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    w.hovered.bg_fill = C::from_rgb(64, 52, 69);
    w.hovered.weak_bg_fill = C::from_rgb(68, 55, 73);
    w.hovered.bg_stroke = Stroke::new(1.0, SPK);
    w.hovered.fg_stroke = Stroke::new(1.5, KNOB);
    w.active.bg_fill = C::from_rgb(82, 66, 88);
    w.active.weak_bg_fill = C::from_rgb(82, 66, 88);
    w.active.bg_stroke = Stroke::new(1.0, ACCENT);
    w.active.fg_stroke = Stroke::new(2.0, KNOB);
    w.open.weak_bg_fill = C::from_rgb(56, 45, 60);
    w.open.bg_stroke = Stroke::new(1.0, LINE);
    for x in [&mut w.noninteractive, &mut w.inactive, &mut w.hovered, &mut w.active, &mut w.open] {
        x.corner_radius = r;
        x.expansion = 0.0;
    }
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 7.0);
        s.spacing.button_padding = egui::vec2(10.0, 4.0);
        s.spacing.interact_size.y = 22.0;
        s.spacing.slider_width = 170.0;
        s.text_styles.insert(TextStyle::Body, FontId::proportional(13.5));
        s.text_styles.insert(TextStyle::Button, FontId::proportional(13.5));
        s.text_styles.insert(TextStyle::Small, FontId::proportional(11.5));
        s.text_styles.insert(TextStyle::Heading, FontId::proportional(19.0));
    });
}

/// Ouvre une adresse dans le navigateur par défaut.
fn open_url(url: &str) {
    let _ = std::process::Command::new("explorer.exe").arg(url).spawn();
}

/// Licences de l'appli, des modèles et des bibliothèques, intégrées à l'exe et ouvertes dans le Bloc-notes.
fn show_licences() {
    const TEXT: &str = concat!(
        "noiseCanceller\r\n==============\r\n\r\n",
        include_str!("../../LICENSE"),
        "\r\n\r\n",
        include_str!("../../packaging/LICENCES.txt"),
        "\r\n\r\n",
        include_str!("../../packaging/THIRD-PARTY-RUST.txt"),
    );
    let path = std::env::temp_dir().join("noiseCanceller-licences.txt");
    if std::fs::write(&path, TEXT.replace("\r\n", "\n").replace('\n', "\r\n")).is_ok() {
        let _ = std::process::Command::new("notepad.exe").arg(path).spawn();
    }
}

fn single_instance() -> bool {
    use windows_sys::Win32::Foundation::{GetLastError, ERROR_ALREADY_EXISTS};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    let name: Vec<u16> = "Local\\noiseCanceller-ta-voix-seule\0".encode_utf16().collect();
    unsafe {
        CreateMutexW(std::ptr::null(), 0, name.as_ptr());
        GetLastError() != ERROR_ALREADY_EXISTS
    }
}

fn main() -> eframe::Result {
    if !single_instance() {
        return Ok(());
    }
    let hidden = std::env::args().any(|a| a == "--cache");
    let settings = Settings::load();
    set_language(&settings.language);
    let shared = Arc::new(Shared::default());
    shared.apply(&settings);
    let sup = Arc::new(Mutex::new(Supervisor { want: settings.clone(), restart: false }));
    supervise(sup.clone(), shared.clone());

    let (px, n) = icon_rgba(true);
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(title())
            .with_inner_size([WIDTH, 560.0])
            .with_min_inner_size([360.0, MIN_H])
            .with_resizable(true)
            .with_visible(!hidden)
            .with_icon(egui::IconData { rgba: px, width: n, height: n }),
        ..Default::default()
    };
    eframe::run_native(
        "noiseCanceller",
        options,
        Box::new(move |cc| {
            apply_style(&cc.egui_ctx);
            let (tx, rx) = channel();
            let menu = Menu::new();
            let open = MenuItem::new(t("Open the panel", "Ouvrir le panneau"), true, None);
            let toggle = CheckMenuItem::new(t("Active", "Actif"), true, settings.enabled, None);
            let quit = MenuItem::new(t("Quit", "Quitter"), true, None);
            menu.append_items(&[&open, &toggle, &PredefinedMenuItem::separator(), &quit]).unwrap();
            let tray = TrayIconBuilder::new()
                .with_tooltip(title())
                .with_icon(tray_icon(settings.enabled))
                .with_menu(Box::new(menu))
                .with_menu_on_left_click(false)
                .build()
                .expect("icône");
            let (ctx, t) = (cc.egui_ctx.clone(), tx.clone());
            TrayIconEvent::set_event_handler(Some(move |e: TrayIconEvent| {
                if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = e {
                    let _ = t.send(UiEvent::Show);
                    ctx.request_repaint();
                }
            }));
            let (ctx, t) = (cc.egui_ctx.clone(), tx);
            let (open_id, toggle_id, quit_id) = (open.id().clone(), toggle.id().clone(), quit.id().clone());
            MenuEvent::set_event_handler(Some(Arc::new(move |e: MenuEvent| {
                let ev = if e.id == open_id {
                    UiEvent::Show
                } else if e.id == toggle_id {
                    UiEvent::Toggle
                } else if e.id == quit_id {
                    UiEvent::Quit
                } else {
                    return;
                };
                let _ = t.send(ev);
                ctx.request_repaint();
            })));
            let mut app = App {
                enroll: Enroll::Idle,
                fit_h: 0.0,
                levels: [-100.0; 3],
                enroll_msg: String::new(),
                voice_desc: profile::describe(),
                trainer: Trainer::default(),
                shown_on: settings.enabled,
                settings,
                shared,
                sup,
                events: rx,
                tray,
                open_item: open,
                toggle_item: toggle,
                quit_item: quit,
                mics: Vec::new(),
                outs: Vec::new(),
            };
            app.refresh_devices();
            Ok(Box::new(app))
        }),
    )
}
