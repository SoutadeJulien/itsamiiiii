//! It's a miiiii! : micro virtuel, ta voix seule. Icône près de l'horloge + panneau de réglages.
#![windows_subsystem = "windows"]

mod momo;

use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui;
use momo::{bold, icon, Icon, Momo, Mood, CREAM, HONEY, INK, NIGHT, THROAT};
use nc_app::engine::{list_devices, Engine, Shared, LISTEN_OFF, LISTEN_PROCESSED, LISTEN_RAW, SCOPE_FFT, SCOPE_HOPS};
use nc_app::i18n::{set_language, t};
use nc_app::tf;
use nc_app::profile;
use nc_app::trainer::Trainer;
use nc_app::settings::{repair_autostart, set_autostart, Settings, ATTACK_MS, RELEASE_MS, SENSITIVITY};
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
    Mute,
    Quit,
}

/// Tête de Momo : réveillée, endormie (en pause) ou muselée (micro coupé).
fn icon_image(on: bool, muted: bool) -> egui::IconData {
    let png: &[u8] = match (on, muted) {
        (_, true) => include_bytes!("../assets/icone-muted.png"),
        (true, _) => include_bytes!("../assets/icone-on.png"),
        (false, _) => include_bytes!("../assets/icone-asleep.png"),
    };
    eframe::icon_data::from_png_bytes(png).expect("icône")
}

fn tray_icon(on: bool, muted: bool) -> tray_icon::Icon {
    let i = icon_image(on, muted);
    tray_icon::Icon::from_rgba(i.rgba, i.width, i.height).unwrap()
}

/// Inscription d'une voix (lecture d'un texte au micro), avec son identifiant.
enum Enroll {
    Idle,
    Recording(Instant, u32),
    Computing(Receiver<Result<profile::Profile, String>>),
}

/// Durée de lecture visée, et minimum avant de pouvoir terminer.
const ENROLL_TARGET: f32 = 120.0;
const ENROLL_MIN: f32 = 45.0;

struct App {
    settings: Settings,
    enroll: Enroll,
    /// La hauteur de la fenêtre a été vérifiée contre celle de l'écran (une fois, à l'ouverture).
    fitted: bool,
    momo: Momo,
    /// Dernière panne du moteur (vide si tout va bien).
    trouble: String,
    /// Niveaux affichés (micro, enceintes, sortie), lissés pour que les jauges ne scintillent pas.
    levels: [f32; 3],
    /// Ce qu'on écoute (brut ou traité), et spectres affichés pendant l'écoute.
    listen_mode: u32,
    spectrum: Spectrum,
    /// Dernier message de l'inscription (réussite ou erreur), et voix enregistrées.
    enroll_msg: String,
    voices: Vec<profile::Info>,
    /// Voix dont on demande confirmation avant de l'effacer.
    forgetting: Option<u32>,
    trainer: Trainer,
    shared: Arc<Shared>,
    sup: Arc<Mutex<Supervisor>>,
    events: Receiver<UiEvent>,
    tray: TrayIcon,
    open_item: MenuItem,
    toggle_item: CheckMenuItem,
    mute_item: CheckMenuItem,
    quit_item: MenuItem,
    mics: Vec<(String, String)>,
    outs: Vec<(String, String)>,
    /// (actif, coupé) montrés par l'icône.
    shown: (bool, bool),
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

    fn start_enroll(&mut self, id: u32) {
        self.shared.set_listen(LISTEN_OFF);
        *self.shared.recording.lock().unwrap() = Some(Vec::new());
        self.enroll = Enroll::Recording(Instant::now(), id);
        self.enroll_msg.clear();
    }

    fn finish_enroll(&mut self, keep: bool) {
        let rec = self.shared.recording.lock().unwrap().take().unwrap_or_default();
        let Enroll::Recording(_, id) = self.enroll else { return };
        if !keep {
            self.enroll = Enroll::Idle;
            return;
        }
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(profile::enroll(id, &rec));
        });
        self.enroll = Enroll::Computing(rx);
    }

    /// Panneau d'inscription : texte à lire, temps, niveau du micro.
    fn enroll_ui(&mut self, ui: &mut egui::Ui, t0: Instant) {
        let el = t0.elapsed().as_secs_f32();
        ui.heading(t("Learning a voice", "Apprendre une voix"));
        ui.label(t(
            "Read this text aloud, normally, at the usual distance from the microphone. Avoid music and other voices while recording.",
            "Lis ce texte à voix haute, normalement, à la distance habituelle du micro. Évite la musique et les autres voix pendant l'enregistrement.",
        ));
        let mic = self.level(ui, 0, self.shared.mic_db.get());
        meter(ui, t("Microphone", "Micro"), mic, MIC, t("What your microphone picks up, before any processing.", "Ce que capte ton micro, avant tout traitement."));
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
        self.voices = profile::list();
        self.enroll_msg.clear();
        self.open_item.set_text(t("Open the panel", "Ouvrir le panneau"));
        self.toggle_item.set_text(t("Active", "Actif"));
        self.mute_item.set_text(t("Microphone muted", "Micro coupé"));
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
    "It's a miiiii!"
}

fn meter(ui: &mut egui::Ui, label: &str, db: f32, color: egui::Color32, help: &str) {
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
            ui.label(egui::RichText::new(txt).small().color(MUTED));
        });
    })
    .response
    .on_hover_text(help);
}

fn device_combo(ui: &mut egui::Ui, id: &str, label: &str, value: &mut String, list: &[(String, String)], default: &str, help: &str) -> bool {
    let current = list.iter().find(|(i, _)| i == value).map(|(_, n)| n.clone()).unwrap_or_else(|| default.to_string());
    let before = value.clone();
    ui.horizontal(|ui| {
        fixed_label(ui, egui::RichText::new(label).color(MUTED)).help(help);
        egui::ComboBox::from_id_salt(id).width(ui.available_width() - 4.0).selected_text(current).show_ui(ui, |ui| {
            ui.selectable_value(value, String::new(), default);
            for (i, n) in list {
                ui.selectable_value(value, i.clone(), n);
            }
        })
        .response
        .help(help);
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
                UiEvent::Mute => {
                    self.settings.muted = !self.settings.muted;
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
                            "Voice recorded ({} s of speech). You can name it above.",
                            "Voix enregistrée ({} s de parole). Tu peux la nommer au-dessus.",
                            p.slices / 2 + 1
                        )
                    }
                    Err(e) => e,
                };
                self.voices = profile::list();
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
            self.voices = profile::list();
        }
        let state = (self.settings.enabled, self.settings.muted);
        if self.shown != state {
            self.shown = state;
            let _ = self.tray.set_icon(Some(tray_icon(state.0, state.1)));
            self.toggle_item.set_checked(state.0);
            self.mute_item.set_checked(state.1);
        }
        if ctx.input(|i| i.viewport().close_requested()) {
            self.shared.set_listen(LISTEN_OFF); // pas d'écoute oubliée, panneau fermé
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        }
    }

    /// Coins transparents autour de la fenêtre arrondie.
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0; 4]
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let sh = self.shared.clone();
        ui.ctx().request_repaint_after(Duration::from_millis(33));
        if !self.fitted {
            self.fitted = fit_screen(ui.ctx());
        }
        // largeur fixe ; centré si Windows élargit quand même la fenêtre
        let full = ui.max_rect();
        let window = egui::Rect::from_min_size(egui::pos2((full.center().x - momo::W / 2.0).max(full.left()).round(), full.top()), egui::vec2(momo::W, full.height()));
        ui.painter().rect_filled(window, momo::ROUND, NIGHT);
        title_bar(ui, window);
        let rect = window.with_min_y(window.top() + BAR);
        let enrolling = match self.enroll {
            Enroll::Recording(t0, _) => Some(t0),
            _ => None,
        };
        let status = sh.status.lock().unwrap().clone();
        // une panne reste affichée pendant les nouveaux essais ; un simple démarrage ne se montre pas
        if status != t("Starting…", "Démarrage…") {
            self.trouble = status;
        }
        let trouble = !self.trouble.is_empty();
        let open = std::array::from_fn(|k| enrolling.is_none() && self.is_open(k));
        let names = sh.names.lock().unwrap().clone();
        let note = if trouble {
            String::new()
        } else {
            // l'autre bout du câble choisi : « CABLE Input (VB-Audio…) » s'appelle « CABLE Output » côté micro
            let name = names[2].split(" (").next().unwrap_or_default();
            if name.is_empty() { "CABLE Output".into() } else { name.replace("Input", "Output") }
        };
        let face = ui.interact(egui::Rect::from_min_size(rect.min + egui::vec2(60.0, 50.0), egui::vec2(350.0, 140.0)), ui.scope_id().with("visage"), egui::Sense::click());
        if face.clicked() {
            self.momo.poke(ui.input(|i| i.time));
        }
        let mood = Mood { asleep: !self.settings.enabled, muted: self.settings.muted, voice: self.voice_level(&sh) };
        let lay = self.momo.draw(ui, rect, open, trouble, enrolling.is_some(), mood, &note);
        for (k, r) in lay.teeth.iter().enumerate() {
            self.tooth(ui, k, *r, enrolling.is_none());
        }
        self.controls(ui, rect);
        if lay.fade <= 0.0 {
            if enrolling.is_none() && !self.is_open(LISTEN) {
                sh.set_listen(LISTEN_OFF);
            }
            return;
        }
        ui.scope_builder(egui::UiBuilder::new().max_rect(lay.inside), |ui| {
            ui.set_opacity(lay.fade);
            if let Some(t0) = enrolling {
                self.enroll_ui(ui, t0);
                return;
            }
            let out = egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                ui.set_max_width(lay.inside.width() - 14.0);
                if trouble {
                    let no_cable = self.trouble.contains("vb-audio.com");
                    ui.label(egui::RichText::new(&self.trouble).color(WARN));
                    if no_cable && ui.button(t("Download VB-CABLE", "Télécharger VB-CABLE")).clicked() {
                        open_url("https://vb-audio.com/Cable/");
                    }
                }
                let mut live = false;
                let mut restart = false;

                if self.section(ui, 0) {
                    body(ui, |ui| {
                        let lv = [self.level(ui, 0, sh.mic_db.get()), self.level(ui, 1, sh.speakers_db.get()), self.level(ui, 2, sh.out_db.get())];
                        meter(ui, t("Microphone", "Micro"), lv[0], MIC, t("What your microphone picks up, before any processing.", "Ce que capte ton micro, avant tout traitement."));
                        meter(ui, t("Speakers", "Enceintes"), lv[1], SPK, t("What the computer plays. This is what echo cancellation removes from your microphone.", "Ce que joue l'ordinateur. C'est ce que l'annulation d'écho retire de ton micro."));
                        meter(ui, t("Output", "Sortie"), lv[2], ACCENT, t("What your apps receive.", "Ce que reçoivent tes applis."));
                        ui.horizontal(|ui| {
                            fixed_label(ui, "");
                            let open = sh.gate_open.load(Relaxed);
                            let muted = self.settings.muted;
                            let open = open && !muted;
                            let mut s = if muted { t("mic muted", "micro coupé") } else if open { t("mic open", "micro ouvert") } else { t("mic closed", "micro fermé") }.to_string();
                            if !muted && self.settings.enabled {
                                s += &match (sh.who.load(Relaxed), sh.heard.load(Relaxed)) {
                                    (1, id) => format!(" · {}", self.voice_name(id)),
                                    (2, 0) => t(" · someone else", " · quelqu'un d'autre").into(),
                                    (2, id) => tf!(" · {} (cut)", " · {} (coupée)", self.voice_name(id)),
                                    _ => String::new(),
                                };
                            }
                            ui.label(egui::RichText::new(s).small().color(if open { ACCENT_TEXT } else { MUTED })).on_hover_text(t(
                                "Open: your voice goes through. Closed: the voice filter lets nothing out.",
                                "Ouvert : ta voix passe. Fermé : le filtre de voix ne laisse rien sortir.",
                            ));
                        });
                    });
                }

                if self.section(ui, 1) {
                    body(ui, |ui| restart |= self.listen_ui(ui, &sh));
                } else {
                    sh.set_listen(LISTEN_OFF);
                }

                if self.section(ui, 2) {
                    body(ui, |ui| self.voices_ui(ui, &sh));
                }

                if self.section(ui, 3) {
                    body(ui, |ui| {
                        live |= ui.checkbox(&mut self.settings.echo, t("Speaker echo cancellation", "Annulation d'écho des enceintes")).help(t("Removes from your microphone what your speakers play (music, game, friends' voices). You mostly hear the difference while you speak. Not needed with headphones.", "Retire de ton micro ce que jouent tes enceintes (musique, jeu, voix des amis). La différence s'entend surtout pendant que tu parles. Inutile au casque.")).changed();
                        live |= self.room_ui(ui, &sh);
                        live |= ui.checkbox(&mut self.settings.voice_gate, t("Voice filter: cuts everything but speech", "Filtre de voix : coupe tout sauf la parole")).help(t("Mutes the microphone whenever nobody is speaking: keyboard, mouse, doors, music between your sentences.", "Coupe le micro dès que personne ne parle : clavier, souris, portes, musique entre tes phrases.")).changed();
                        ui.add_enabled_ui(self.settings.voice_gate, |ui| {
                            ui.indent("toi", |ui| {
                                live |= ui.checkbox(&mut self.settings.only_me, t("Only recorded voices (cuts everyone else)", "Seulement les voix enregistrées (coupe les autres)")).help(t("The filter only opens for the voices recorded in the \"Voices\" section. Off, only the voices you marked as cut there are cut.", "Le filtre ne s'ouvre que pour les voix enregistrées dans la section « Voix ». Désactivé, seules les voix que tu y as marquées coupées le sont.")).changed();
                            });
                            ui.add_space(2.0);
                            let s = &mut self.settings;
                            live |= slider(ui, t("Sensitivity", "Sensibilité"), egui::Slider::new(&mut s.sensitivity, 0..=100).suffix(" %"), t(
                                "Raise it if the filter opens late or cuts you when you speak softly or far from the microphone. Too high, a few noises can get through.",
                                "Monte-la si le filtre s'ouvre en retard ou te coupe quand tu parles doucement ou loin du micro. Trop haute, quelques bruits peuvent passer.",
                            ));
                            live |= time_slider(ui, t("Attack", "Attaque"), &mut s.attack_ms, 1..=200, t("How fast the filter opens when you start speaking. Too slow, it softens the start of words.", "Vitesse d'ouverture quand tu commences à parler. Trop lente, elle adoucit le début des mots."));
                            live |= time_slider(ui, t("Release", "Relâchement"), &mut s.release_ms, 10..=2000, t("How gently the sound fades once you stop speaking. Longer is more natural, but lets more noise through.", "Douceur du fondu quand tu arrêtes de parler. Plus long, c'est plus naturel, mais plus de bruit passe."));
                            if (s.sensitivity, s.attack_ms, s.release_ms) != (SENSITIVITY, ATTACK_MS, RELEASE_MS) {
                                ui.horizontal(|ui| {
                                    fixed_label(ui, "");
                                    if ui.button(t("Reset to default", "Valeurs d'origine")).help(t("Resets sensitivity, attack and release.", "Remet la sensibilité, l'attaque et le relâchement d'origine.")).clicked() {
                                        (s.sensitivity, s.attack_ms, s.release_ms) = (SENSITIVITY, ATTACK_MS, RELEASE_MS);
                                        live = true;
                                    }
                                });
                            }
                        });
                    });
                }

                if self.section(ui, 4) {
                    body(ui, |ui| {
                        restart |= device_combo(ui, "mic", t("Microphone", "Micro"), &mut self.settings.mic, &self.mics, t("Windows default microphone", "Micro par défaut de Windows"), t("The real microphone to clean.", "Le vrai micro à nettoyer."));
                        ui.horizontal(|ui| {
                            fixed_label(ui, egui::RichText::new(t("Input", "Entrée")).color(MUTED));
                            for c in 0..2 {
                                restart |= ui.radio_value(&mut self.settings.mic_channel, c, format!("{}", c + 1)).help(t("The input your microphone is plugged into on your audio interface.", "L'entrée où ton micro est branché sur ta carte son.")).changed();
                            }
                        });
                        restart |= device_combo(ui, "spk", t("Speakers", "Enceintes"), &mut self.settings.speakers, &self.outs, t("Windows default output", "Sortie par défaut de Windows"), t("The speakers whose sound comes back into your microphone: their echo is removed.", "Les enceintes dont le son revient dans ton micro : c'est leur écho qui est retiré."));
                        restart |= device_combo(ui, "out", t("To", "Vers"), &mut self.settings.output, &self.outs, t("CABLE Input (automatic)", "CABLE Input (automatique)"), t("The virtual cable that carries your cleaned voice to the other apps. Leave it on automatic.", "Le câble virtuel qui apporte ta voix nettoyée aux autres applis. Laisse sur automatique."));
                        ui.horizontal(|ui| {
                            fixed_label(ui, "");
                            if ui.button(t("Refresh the list", "Actualiser la liste")).help(t("If you have just plugged in a device.", "Si tu viens de brancher un appareil.")).clicked() {
                                self.refresh_devices();
                            }
                        });
                    });
                }

                if self.section(ui, 5) {
                    body(ui, |ui| {
                        ui.add_enabled_ui(self.settings.echo, |ui| {
                            live |= ui.checkbox(&mut self.settings.echo_network, t("Residual echo network (reverberation)", "Réseau anti-écho résiduel (réverbération)")).help(t("Second echo pass: a small neural network removes the reverberation left by the first. It can slightly lower your voice; turn it off if you always use headphones.", "Deuxième passe d'anti-écho : un petit réseau de neurones retire la réverbération laissée par la première. Il peut baisser un peu ta voix ; coupe-le si tu es toujours au casque.")).changed();
                        });
                        ui.add_enabled_ui(self.settings.voice_gate, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(t("Lookahead", "Avance"));
                                let r = sketch_slider(ui, egui::Slider::new(&mut self.settings.lookahead_ms, 30..=500).suffix(" ms").step_by(10.0));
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
                        if ui.checkbox(&mut self.settings.autostart, t("Start with Windows", "Lancer au démarrage de Windows")).help(t("Starts hidden, next to the clock.", "Démarre caché, près de l'horloge.")).changed() {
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
                        if ui.button(t("Licences", "Licences")).clicked() {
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
                        )
                        .on_hover_text(t(
                            "Added delay: how late your voice reaches the others. Measured echo: time between the speakers and your microphone. Dropouts: small gaps in the sound sent.",
                            "Retard ajouté : le retard avec lequel les autres t'entendent. Écho mesuré : le temps entre les enceintes et ton micro. Coupures : petits trous dans le son envoyé.",
                        ));
                    });
                }

                if live || restart {
                    self.changed(restart);
                }
            });
            self.momo.content = out.content_size.y;
        });
    }
}

/// Une section de réglages, et la dent qui l'ouvre.
struct Section {
    key: &'static str,
    icon: Icon,
    tooth: &'static str,
    title: &'static str,
    help: &'static str,
}

const LISTEN: usize = 1;

fn sections(k: usize) -> Section {
    match k {
        0 => Section {
            key: "levels",
            icon: Icon::Levels,
            tooth: t("Levels", "Niveaux"),
            title: t("Levels", "Niveaux"),
            help: t("Volume of your microphone, of what your speakers play, and of what the other apps receive.", "Volume de ton micro, de ce que jouent tes enceintes, et de ce que reçoivent les autres applis."),
        },
        1 => Section {
            key: "listen",
            icon: Icon::Headphones,
            tooth: t("Listen", "Écouter"),
            title: t("Listen to my microphone", "Écouter mon micro"),
            help: t("Hear your own microphone, before or after processing, with graphs to compare them.", "Entends ton propre micro, avant ou après traitement, avec des graphes pour comparer."),
        },
        2 => Section {
            key: "voice",
            icon: Icon::Mic,
            tooth: t("Voices", "Voix"),
            title: t("Voices", "Voix"),
            help: t("Teaches the app to recognise people's voices, and choose who goes through and who is cut.", "Apprend à l'appli à reconnaître les voix, et choisis qui passe et qui est coupé."),
        },
        3 => Section {
            key: "processing",
            icon: Icon::Filters,
            tooth: t("Filters", "Filtres"),
            title: t("Processing", "Traitements"),
            help: t("Everything that is removed from your microphone before the other apps hear it.", "Tout ce qui est retiré de ton micro avant que les autres applis l'entendent."),
        },
        4 => Section {
            key: "devices",
            icon: Icon::Plug,
            tooth: t("Devices", "Appareils"),
            title: t("Devices", "Périphériques"),
            help: t("Which microphone to clean, which speakers to remove the echo of, and where to send the result.", "Quel micro nettoyer, de quelles enceintes retirer l'écho, et où envoyer le résultat."),
        },
        _ => Section {
            key: "advanced",
            icon: Icon::Gear,
            tooth: t("More", "Avancé"),
            title: t("Advanced", "Avancé"),
            help: t("Finer settings, startup, language and technical figures.", "Réglages fins, démarrage, langue et mesures techniques."),
        },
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

    fn is_open(&self, k: usize) -> bool {
        *self.settings.sections.get(sections(k).key).unwrap_or(&false)
    }

    /// Titre d'une section ouverte ; l'état ouvert/fermé est gardé dans les réglages.
    fn section(&mut self, ui: &mut egui::Ui, k: usize) -> bool {
        if !self.is_open(k) {
            return false;
        }
        ui.add_space(4.0);
        let r = ui.label(egui::RichText::new(sections(k).title).font(bold(13.5)).color(HONEY));
        let y = r.rect.bottom() + 2.0;
        ui.painter().hline(ui.max_rect().x_range(), y, egui::Stroke::new(1.0, HONEY.gamma_multiply(0.35)));
        ui.add_space(3.0);
        true
    }

    /// Une dent : icône et nom, un clic ouvre ou ferme sa section.
    fn tooth(&mut self, ui: &mut egui::Ui, k: usize, r: egui::Rect, enabled: bool) {
        let s = sections(k);
        let open = self.is_open(k);
        let sense = if enabled { egui::Sense::click() } else { egui::Sense::hover() };
        let resp = ui.interact(r, ui.scope_id().with(("dent", k)), sense);
        resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Button, enabled, open, s.title));
        let p = ui.painter();
        let size = if resp.hovered() && enabled { 20.0 } else { 17.0 };
        icon(p, egui::pos2(r.center().x, r.top() + 18.0), size, s.icon, INK);
        p.text(egui::pos2(r.center().x, r.top() + 36.0), egui::Align2::CENTER_CENTER, s.tooth, bold(10.5), INK);
        if resp.has_focus() {
            p.rect_stroke(r.shrink(6.0), 8.0, egui::Stroke::new(2.0, THROAT), egui::StrokeKind::Inside);
        }
        if resp.clicked() {
            self.settings.sections.insert(s.key.into(), !open);
            self.settings.save();
        }
        resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(format!("{}\n{}", s.title, s.help));
    }

    /// Au-dessus de sa tête : marche ou pause, volume de sortie, couper le micro.
    fn controls(&mut self, ui: &mut egui::Ui, rect: egui::Rect) {
        let at = |x: f32, w: f32| egui::Rect::from_min_size(rect.min + egui::vec2(x, 14.0), egui::vec2(w, 32.0));
        let on = self.settings.enabled;
        let help = t("Paused, your microphone goes through untouched.", "En pause, ton micro passe tel quel, sans aucun traitement.");
        if pill(ui, at(16.0, 96.0), None, if on { t("Active", "Actif") } else { t("Paused", "En pause") }, if on { INK } else { CREAM }, if on { HONEY } else { INK }).help(help).clicked() {
            self.settings.enabled = !on;
            self.changed(false);
        }
        let muted = self.settings.muted;
        let help = t("The other apps only receive silence. Also in the menu of the icon next to the clock.", "Les autres applis ne reçoivent que du silence. Aussi dans le menu de l'icône près de l'horloge.");
        let (i, label, fill, col) = if muted { (Icon::MicOff, t("Muted", "Coupé"), MUTE, KNOB) } else { (Icon::Mic, t("Mute", "Couper"), CREAM, INK) };
        if pill(ui, at(358.0, 96.0), Some(i), label, fill, col).help(help).clicked() {
            self.settings.muted = !muted;
            self.changed(false);
        }
        let r = at(120.0, 230.0);
        ui.painter().rect(r, SKETCH, CREAM, egui::Stroke::new(1.5, INK), egui::StrokeKind::Inside);
        icon(ui.painter(), r.left_center() + egui::vec2(18.0, 0.0), 17.0, Icon::Volume, INK);
        let inner = egui::Rect::from_min_max(r.min + egui::vec2(32.0, 4.0), r.max - egui::vec2(8.0, 4.0));
        let changed = ui
            .scope_builder(egui::UiBuilder::new().max_rect(inner).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
                let v = ui.visuals_mut();
                v.selection.bg_fill = INK;
                v.override_text_color = Some(INK);
                for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active] {
                    w.bg_fill = egui::Color32::from_rgb(222, 196, 180);
                    w.weak_bg_fill = egui::Color32::TRANSPARENT;
                    w.bg_stroke = egui::Stroke::NONE;
                    w.fg_stroke = egui::Stroke::new(1.5, INK);
                }
                ui.spacing_mut().slider_width = 112.0;
                ui.spacing_mut().button_padding.x = 2.0;
                ui.add_enabled(on, egui::Slider::new(&mut self.settings.volume_db, 0..=20).prefix("+").suffix(" dB")).help(t(
                    "Makes your voice louder for the other apps. Peaks are held back so that it never saturates. No effect when paused.",
                    "Monte le son de ta voix pour les autres applis. Les pointes sont retenues pour ne jamais saturer. Sans effet en pause.",
                ))
                .changed()
            })
            .inner;
        if changed {
            self.changed(false);
        }
    }

    /// Ta voix passe-t-elle, et à quel point ? (0 à 1) C'est ce qui fait dresser les oreilles de Momo.
    fn voice_level(&self, sh: &Shared) -> f32 {
        let s = &self.settings;
        let open = s.enabled && !s.muted && sh.gate_open.load(Relaxed) && sh.who.load(Relaxed) != 2;
        // avant le volume ajouté : il ne doit pas faire passer un murmure pour un cri
        if open { ((sh.out_db.get() - s.volume_db as f32 + 55.0) / 25.0).clamp(0.0, 1.0) } else { 0.0 }
    }

    /// Section « Écouter mon micro » : brut ou traité, au casque, avec les graphes pendant l'écoute.
    /// Renvoie vrai si l'appareil d'écoute a changé.
    fn listen_ui(&mut self, ui: &mut egui::Ui, sh: &Shared) -> bool {
        let on = sh.listen.load(Relaxed) != LISTEN_OFF;
        ui.horizontal(|ui| {
            if ui.button(if on { t("Stop", "Arrêter") } else { t("Listen", "Écouter") }).help(t("Plays your microphone in your headphones. On speakers, the sound would loop back into the microphone.", "Joue ton micro dans ton casque. Sur des enceintes, le son reviendrait en boucle dans le micro.")).clicked() {
                sh.set_listen(if on { LISTEN_OFF } else { self.listen_mode });
            }
            ui.add_space(6.0);
            let mut changed = ui.radio_value(&mut self.listen_mode, LISTEN_RAW, t("Without processing", "Sans traitement")).help(t("Your microphone as it is.", "Ton micro tel quel.")).changed();
            changed |= ui.radio_value(&mut self.listen_mode, LISTEN_PROCESSED, t("With processing", "Avec traitement")).help(t("What the other apps receive.", "Ce que reçoivent les autres applis.")).changed();
            if changed && on {
                sh.set_listen(self.listen_mode);
            }
        });
        let restart = device_combo(ui, "mon", t("Play on", "Écouter sur"), &mut self.settings.monitor, &self.outs, t("Windows default output", "Sortie par défaut de Windows"), t("Where you hear yourself: pick your headphones.", "Où tu t'entends : choisis ton casque."));
        let msg = sh.listen_msg.lock().unwrap().clone();
        if !msg.is_empty() {
            ui.label(egui::RichText::new(msg).small().color(WARN));
        } else {
            ui.label(
                egui::RichText::new(t(
                    "Use headphones. With processing, you hear yourself slightly late.",
                    "Mets un casque. Avec traitement, tu t'entends avec un léger retard.",
                ))
                .small()
                .color(MUTED),
            );
        }
        if on {
            let (peaks, tail) = {
                let s = sh.scope.lock().unwrap();
                (s.peaks.iter().copied().collect::<Vec<_>>(), [0, 1].map(|i| s.tail[i].iter().copied().collect::<Vec<f32>>()))
            };
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                for (c, s) in [(MIC, t("without processing", "sans traitement")), (ACCENT, t("with processing", "avec traitement"))] {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().rect_filled(r, 3.0, c);
                    ui.label(egui::RichText::new(s).small().color(MUTED));
                }
            });
            wave_graph(ui, &peaks);
            self.spectrum.update(&tail, ui.input(|i| i.unstable_dt).clamp(0.0, 0.1));
            self.spectrum.graph(ui);
        }
        restart
    }

    /// Bruit de la pièce : case, enregistrement de la pièce vide et force. Renvoie vrai si un réglage change.
    fn room_ui(&mut self, ui: &mut egui::Ui, sh: &Shared) -> bool {
        let mut live = false;
        let left = sh.room_left.load(Relaxed);
        let ready = sh.room_ready.load(Relaxed);
        let s = &mut self.settings;
        let label = t("Room noise: removes the noise of your empty room", "Bruit de la pièce : retire le bruit de ta pièce vide");
        ui.add_enabled_ui(ready, |ui| live |= ui.checkbox(&mut s.room, label).help(t("Removes steady noises (fan, hiss, computer), even while you speak. Not keyboards or doors. Record your empty room first.", "Retire les bruits constants (ventilateur, souffle, PC), même pendant que tu parles. Pas un clavier ni une porte. Enregistre d'abord ta pièce vide.")).changed());
        ui.indent("piece", |ui| {
            if left > 0 {
                ui.horizontal(|ui| {
                    let total = (s.room_secs * 100).max(1) as f32;
                    ui.add(
                        egui::ProgressBar::new(1.0 - left as f32 / total)
                            .desired_width(200.0)
                            .text(tf!("Stay silent: {} s", "Ne fais aucun bruit : {} s", left.div_ceil(100))),
                    );
                    if ui.button(t("Cancel", "Annuler")).clicked() {
                        sh.room_left.store(0, Relaxed);
                    }
                });
                ui.ctx().request_repaint_after(Duration::from_millis(100));
                return;
            }
            ui.horizontal(|ui| {
                let b = ui.button(if ready { t("Record again", "Réenregistrer") } else { t("Record my room", "Enregistrer ma pièce") });
                if b.on_hover_text(t(
                    "Turn off music, don't speak, and leave on what usually hums (fan, computer).",
                    "Coupe la musique, ne parle pas, et laisse tourner ce qui ronronne d'habitude (ventilateur, PC).",
                ))
                .clicked()
                {
                    sh.room_msg.lock().unwrap().clear();
                    sh.room_left.store(s.room_secs * 100, Relaxed);
                    s.room = true; // prend effet dès que l'enregistrement est fini
                    live = true;
                }
                live |= ui.add(egui::DragValue::new(&mut s.room_secs).range(3..=60).suffix(" s")).help(t("Length of the recording. Drag, or click to type.", "Durée de l'enregistrement. Fais glisser, ou clique pour écrire.")).changed();
            });
            ui.add_enabled_ui(ready && s.room, |ui| {
                live |= slider(ui, t("Strength", "Force"), egui::Slider::new(&mut s.room_db, 3..=20).suffix(" dB"), t(
                    "How much the room noise is lowered at most. Higher, your voice can sound hollow.",
                    "Baisse maximale du bruit de la pièce. Plus haut, ta voix peut sonner creux.",
                ));
            });
            let msg = sh.room_msg.lock().unwrap().clone();
            if !msg.is_empty() {
                ui.label(egui::RichText::new(msg).small().color(WARN));
            }
        });
        live
    }

    /// Nom d'une voix, ou « Voix 2 » tant qu'elle n'en a pas.
    fn voice_name(&self, id: u32) -> String {
        match self.settings.voices.get(&id).map(|v| v.name.trim()) {
            Some(n) if !n.is_empty() => n.into(),
            _ => tf!("Voice {}", "Voix {}", id),
        }
    }

    /// Section « Voix » : les voix enregistrées (nom, coupée ou non), inscription, affinage.
    fn voices_ui(&mut self, ui: &mut egui::Ui, sh: &Shared) {
        let tp = self.trainer.state.lock().unwrap().clone();
        let idle = matches!(self.enroll, Enroll::Idle);
        let heard = if self.settings.enabled { sh.heard.load(Relaxed) } else { 0 };
        if self.voices.is_empty() {
            ui.label(t("No voice recorded yet: nobody is cut.", "Aucune voix enregistrée : personne n'est coupé."));
        } else if !self.settings.voice_gate {
            ui.label(egui::RichText::new(t("The voice filter is off (Filters): nobody is cut.", "Le filtre de voix est désactivé (Filtres) : personne n'est coupé.")).small().color(WARN));
        }
        for v in self.voices.clone() {
            ui.push_id(v.id, |ui| self.voice_row(ui, &v, heard == v.id, idle && !tp.running));
        }
        ui.add_space(2.0);
        if let Enroll::Computing(..) = self.enroll {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(t("Analysing the voice…", "Analyse de la voix…"));
            });
        } else if let Some(id) = profile::free_id().filter(|_| !tp.running) {
            let label = if self.voices.is_empty() { t("Record my voice…", "Enregistrer ma voix…") } else { t("Add a voice…", "Ajouter une voix…") };
            if ui.button(label).help(t("The person reads a text aloud for about 2 minutes; the app learns their voice from it. Do it at the usual distance from the microphone.", "La personne lit un texte à voix haute pendant environ 2 minutes, et l'appli en tire sa voix. À faire à la distance habituelle du micro.")).clicked() {
                self.start_enroll(id);
            }
        }
        if tp.running {
            ui.label(egui::RichText::new(tf!("Improving recognition: {}", "Amélioration de la reconnaissance : {}", self.voice_name(tp.voice))).small().color(MUTED));
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(&tp.step);
            });
            if let Some(f) = tp.frac {
                ui.add(egui::ProgressBar::new(f).desired_height(6.0).fill(ACCENT));
            }
            if ui.button(t("Cancel fine-tuning", "Annuler l'affinage")).clicked() {
                self.trainer.cancel();
            }
        }
        if !self.enroll_msg.is_empty() {
            ui.label(egui::RichText::new(&self.enroll_msg).small().color(MUTED));
        }
    }

    /// Une voix : témoin (on l'entend), nom, coupée ou non, et le reste dans un menu.
    fn voice_row(&mut self, ui: &mut egui::Ui, v: &profile::Info, heard: bool, idle: bool) {
        const PILL: f32 = 84.0;
        const MORE: f32 = 34.0;
        const CHECK: f32 = 16.0;
        ui.horizontal(|ui| {
            let (dot, r) = ui.allocate_exact_size(egui::vec2(10.0, 24.0), egui::Sense::hover());
            if heard {
                ui.painter().circle_filled(dot.center(), 4.5, HONEY);
            } else {
                ui.painter().circle_stroke(dot.center(), 4.0, egui::Stroke::new(1.2, LINE));
            }
            r.on_hover_text(t("Lit when the microphone recognises this voice.", "Allumé quand le micro reconnaît cette voix."));
            let hint = self.voice_name(v.id);
            let rule = self.settings.voices.entry(v.id).or_default();
            let width = ui.available_width() - PILL - MORE - CHECK - 4.0 * ui.spacing().item_spacing.x - 8.0;
            let edit = ui.add(egui::TextEdit::singleline(&mut rule.name).id_salt("nom").hint_text(tf!("{}: name?", "{} : nom ?", hint)).char_limit(24).desired_width(width));
            let mut changed = edit.help(&v.desc).changed();
            // place gardée même sans la coche, pour que les boutons restent alignés
            let (r, resp) = ui.allocate_exact_size(egui::vec2(CHECK, 24.0), egui::Sense::hover());
            if v.improved {
                icon(ui.painter(), r.center(), CHECK, Icon::Check, HONEY);
                resp.on_hover_text(&v.desc);
            }
            let (i, label, fill, col) = if rule.cut { (Icon::MicOff, t("Cut", "Coupée"), MUTE, KNOB) } else { (Icon::Mic, t("On", "Passe"), CREAM, INK) };
            let (r, _) = ui.allocate_exact_size(egui::vec2(PILL, 24.0), egui::Sense::hover());
            if pill(ui, r, Some(i), label, fill, col).help(t("Click to choose whether this voice goes through your microphone or is cut.", "Clique pour choisir si cette voix passe dans ton micro ou si elle est coupée.")).clicked() {
                rule.cut = !rule.cut;
                changed = true;
            }
            if changed {
                self.changed(false);
            }
            ui.menu_button("…", |ui| {
                ui.horizontal(|ui| {
                    if v.improved {
                        let (r, _) = ui.allocate_exact_size(egui::vec2(14.0, 14.0), egui::Sense::hover());
                        icon(ui.painter(), r.center(), 14.0, Icon::Check, HONEY);
                    }
                    ui.label(egui::RichText::new(&v.desc).small().color(if v.improved { HONEY } else { MUTED }));
                });
                if ui.add_enabled(idle, egui::Button::new(t("Record again…", "Réenregistrer…"))).clicked() {
                    self.start_enroll(v.id);
                }
                let help = t("Trains the detector on the recording, on this computer: this voice is told apart from others faster and more surely. ~15 min; needs internet the first time (~650 MB).", "Entraîne le détecteur sur l'enregistrement, sur cet ordinateur : cette voix est distinguée des autres plus vite et plus sûrement. ~15 min ; internet nécessaire la 1re fois (~650 Mo).");
                if ui.add_enabled(idle && v.recording, egui::Button::new(if v.improved { t("Improve again", "Améliorer de nouveau") } else { t("Improve recognition", "Améliorer la reconnaissance") })).help(help).clicked() {
                    self.enroll_msg.clear();
                    self.trainer.start(v.id);
                }
                if ui.add_enabled(idle, egui::Button::new(t("Forget…", "Oublier…"))).clicked() {
                    self.forgetting = Some(v.id);
                }
            });
        });
        if self.forgetting == Some(v.id) {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(tf!("Erase {} and its recording?", "Effacer {} et son enregistrement ?", self.voice_name(v.id))).color(WARN));
                if ui.add_enabled(idle, egui::Button::new(t("Erase", "Effacer"))).clicked() {
                    profile::forget(v.id);
                    self.settings.voices.remove(&v.id);
                    self.voices = profile::list();
                    self.enroll_msg.clear();
                    self.forgetting = None;
                    self.changed(true);
                }
                if ui.button(t("Keep", "Garder")).clicked() {
                    self.forgetting = None;
                }
            });
        }
    }
}

/// Explication au survol, aussi quand le réglage est grisé.
trait Help {
    fn help(self, text: &str) -> Self;
}

impl Help for egui::Response {
    fn help(self, text: &str) -> Self {
        self.on_hover_text(text).on_disabled_hover_text(text)
    }
}

/// Coins inégaux, comme tracés à la main.
const SKETCH: egui::CornerRadius = egui::CornerRadius { nw: 13, ne: 9, sw: 10, se: 15 };

/// Bouton au crayon posé à un endroit précis.
fn pill(ui: &mut egui::Ui, r: egui::Rect, i: Option<Icon>, label: &str, fill: egui::Color32, col: egui::Color32) -> egui::Response {
    let resp = ui.interact(r, ui.scope_id().with(("pastille", r.left() as i32)), egui::Sense::click());
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, label));
    let edge = if resp.hovered() || resp.has_focus() { HONEY } else if fill == CREAM { INK } else { CREAM };
    let p = ui.painter();
    p.rect(r, SKETCH, fill, egui::Stroke::new(1.5, edge), egui::StrokeKind::Inside);
    let g = p.layout_no_wrap(label.into(), bold(12.5), col);
    let w = g.size().x + if i.is_some() { 21.0 } else { 0.0 };
    let x = r.center().x - w / 2.0;
    if let Some(i) = i {
        icon(p, egui::pos2(x + 8.0, r.center().y), 17.0, i, col);
    }
    p.galley(egui::pos2(x + w - g.size().x, r.center().y - g.size().y / 2.0), g, col);
    resp.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// Une fenêtre qui a une région perd le cadre moderne, et Windows peint alors l'ancien (barre grise) à
/// chaque changement de focus. On retire la barre de titre du style, même quand winit la remet, et on
/// ne laisse rien peindre hors de notre contenu.
unsafe extern "system" fn no_frame(hwnd: windows_sys::Win32::Foundation::HWND, msg: u32, wp: usize, lp: isize, _id: usize, _data: usize) -> isize {
    use windows_sys::Win32::UI::{Shell::DefSubclassProc, WindowsAndMessaging::*};
    unsafe {
        match msg {
            WM_NCPAINT => 0,
            WM_NCACTIVATE => DefSubclassProc(hwnd, msg, wp, -1), // -1 : ne pas repeindre le cadre
            WM_STYLECHANGING if wp as i32 == GWL_STYLE => {
                let r = DefSubclassProc(hwnd, msg, wp, lp);
                (*(lp as *mut STYLESTRUCT)).styleNew &= !WS_CAPTION;
                r
            }
            _ => DefSubclassProc(hwnd, msg, wp, lp),
        }
    }
}

/// Retire ce que Windows 11 dessine autour de la fenêtre (arrondi de 8 px, liseré) et fait respecter
/// la transparence de nos pixels : seul l'arrondi de Momo reste visible.
fn strip_frame(cc: &eframe::CreationContext<'_>) {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use windows_sys::Win32::Graphics::{Dwm::*, Gdi::{CreateRectRgn, SetWindowRgn}};
    use windows_sys::Win32::UI::{Shell::SetWindowSubclass, WindowsAndMessaging::{GetWindowLongPtrW, SetWindowLongPtrW, GWL_STYLE}};
    let Ok(RawWindowHandle::Win32(w)) = cc.window_handle().map(|h| h.as_raw()) else { return };
    let hwnd = w.hwnd.get() as windows_sys::Win32::Foundation::HWND;
    let margins = windows_sys::Win32::UI::Controls::MARGINS { cxLeftWidth: -1, cxRightWidth: -1, cyTopHeight: -1, cyBottomHeight: -1 };
    let (corner, border): (i32, u32) = (DWMWCP_DONOTROUND as i32, DWMWA_COLOR_NONE);
    unsafe {
        DwmSetWindowAttribute(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE as u32, (&raw const corner).cast(), 4);
        DwmSetWindowAttribute(hwnd, DWMWA_BORDER_COLOR as u32, (&raw const border).cast(), 4);
        DwmExtendFrameIntoClientArea(hwnd, &margins);
        // Une fenêtre qui a une région n'a plus ni ombre ni liseré, qui sont carrés. Elle est bien plus
        // grande que la fenêtre, donc elle n'a pas à suivre sa taille ; elle retire seulement la
        // première ligne, que winit réserve à l'ombre et que Windows peint en clair.
        SetWindowRgn(hwnd, CreateRectRgn(0, 1, 20_000, 20_000), 1);
        // sans barre de titre dans le style, Windows n'a plus rien à redessiner par-dessus Momo
        SetWindowSubclass(hwnd, Some(no_frame), 1, 0);
        SetWindowLongPtrW(hwnd, GWL_STYLE, GetWindowLongPtrW(hwnd, GWL_STYLE));
    }
}

/// Barre de titre maison (la fenêtre n'a plus celle de Windows, qui limite l'arrondi des coins) :
/// déplacer, réduire, fermer, et changer la hauteur par le bas.
fn title_bar(ui: &mut egui::Ui, window: egui::Rect) {
    use egui::ViewportCommand as Cmd;
    let bar = window.with_max_y(window.top() + BAR + 8.0);
    let drag = ui.interact(bar, ui.scope_id().with("barre"), egui::Sense::drag());
    if drag.drag_started_by(egui::PointerButton::Primary) {
        ui.ctx().send_viewport_cmd(Cmd::StartDrag);
    }
    ui.painter().text(egui::pos2(window.center().x, window.top() + 20.0), egui::Align2::CENTER_CENTER, title(), bold(14.0), CREAM);
    for (x, close, name) in [(66.0, false, t("Minimize", "Réduire")), (38.0, true, t("Close (keeps running next to the clock)", "Fermer (continue près de l'horloge)"))] {
        let c = egui::pos2(window.right() - x, window.top() + 20.0);
        let r = ui.interact(egui::Rect::from_center_size(c, egui::vec2(26.0, 26.0)), ui.scope_id().with(("fenêtre", close)), egui::Sense::click());
        r.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, true, name));
        let p = ui.painter();
        if r.hovered() || r.has_focus() {
            p.circle_filled(c, 12.0, if close { MUTE } else { CREAM.gamma_multiply(0.22) });
        }
        let s = egui::Stroke::new(1.5, CREAM);
        if close {
            p.line_segment([c - egui::vec2(4.0, 4.0), c + egui::vec2(4.0, 4.0)], s);
            p.line_segment([c + egui::vec2(-4.0, 4.0), c + egui::vec2(4.0, -4.0)], s);
        } else {
            p.line_segment([c - egui::vec2(4.5, 0.0), c + egui::vec2(4.5, 0.0)], s);
        }
        if r.clicked() {
            ui.ctx().send_viewport_cmd(if close { Cmd::Close } else { Cmd::Minimized(true) });
        }
        r.on_hover_text(name);
    }
    let edge = egui::Rect::from_min_max(egui::pos2(window.left() + momo::ROUND, window.bottom() - 6.0), egui::pos2(window.right() - momo::ROUND, window.bottom()));
    let edge = ui.interact(edge, ui.scope_id().with("bas"), egui::Sense::drag()).on_hover_cursor(egui::CursorIcon::ResizeVertical);
    if edge.drag_started_by(egui::PointerButton::Primary) {
        ui.ctx().send_viewport_cmd(Cmd::BeginResize(egui::ResizeDirection::South));
    }
}

/// Réduit la fenêtre si l'écran est trop bas pour elle. Rend `false` tant que l'écran n'est pas connu.
fn fit_screen(ctx: &egui::Context) -> bool {
    let Some(m) = ctx.input(|i| i.viewport().monitor_size) else { return false };
    if momo::H + BAR > m.y - 80.0 {
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(egui::vec2(momo::W, (m.y - 80.0).max(MIN_H))));
    }
    true
}

/// Curseur au crayon : la partie remplie en crème, le reste en creux.
fn sketch_slider(ui: &mut egui::Ui, s: egui::Slider<'_>) -> egui::Response {
    ui.scope(|ui| {
        let v = ui.visuals_mut();
        v.selection.bg_fill = KNOB;
        for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active] {
            w.bg_fill = LINE;
        }
        ui.add(s)
    })
    .inner
}

/// Curseur avec son libellé ; l'explication s'affiche au survol des deux.
fn slider(ui: &mut egui::Ui, label: &str, s: egui::Slider<'_>, help: &str) -> bool {
    ui.horizontal(|ui| {
        fixed_label(ui, label).help(help);
        sketch_slider(ui, s).help(help).changed()
    })
    .inner
}

/// Curseur de durée (échelle logarithmique).
fn time_slider(ui: &mut egui::Ui, label: &str, v: &mut u32, range: std::ops::RangeInclusive<u32>, help: &str) -> bool {
    slider(ui, label, egui::Slider::new(v, range).logarithmic(true).suffix(" ms"), help)
}

/// Cadre d'un graphe, avec son titre ; renvoie la zone de dessin.
fn graph_frame(ui: &mut egui::Ui, h: f32, title: &str) -> egui::Rect {
    ui.label(egui::RichText::new(title).small().color(MUTED));
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), h), egui::Sense::hover());
    ui.painter().rect_filled(rect, 6.0, SURFACE);
    rect.shrink2(egui::vec2(6.0, 5.0))
}

/// Volume des 5 dernières secondes : le brut derrière, le traité devant.
fn wave_graph(ui: &mut egui::Ui, peaks: &[[f32; 2]]) {
    let r = graph_frame(ui, 72.0, t("Volume, last 5 seconds", "Volume, 5 dernières secondes"));
    let p = ui.painter();
    // hauteur en dB (-60 à 0) : les sons faibles restent visibles
    let h = |v: f32| ((20.0 * v.max(1e-6).log10() + 60.0) / 60.0).clamp(0.0, 1.0) * r.height() * 0.5;
    let step = r.width() / SCOPE_HOPS as f32;
    let x0 = r.right() - peaks.len() as f32 * step;
    for (i, c) in [(0, MIC), (1, ACCENT)] {
        // un trait par pixel : la plus forte des trames qui y tombent
        let mut k = 0;
        while k < peaks.len() {
            let px = (x0 + k as f32 * step).floor();
            let mut m = 0.0f32;
            while k < peaks.len() && (x0 + k as f32 * step).floor() == px {
                m = m.max(peaks[k][i]);
                k += 1;
            }
            let a = h(m);
            if a > 0.5 {
                p.vline(px + 0.5, r.center().y - a..=r.center().y + a, egui::Stroke::new(1.0, c));
            }
        }
    }
    p.hline(r.x_range(), r.center().y, egui::Stroke::new(1.0, LINE));
}

/// Spectres du brut et du traité, en points répartis sur une échelle logarithmique de fréquences.
struct Spectrum {
    fft: Arc<dyn realfft::RealToComplex<f32>>,
    db: [Vec<f32>; 2],
}

impl Spectrum {
    const POINTS: usize = 140;
    const F0: f32 = 80.0;
    const F1: f32 = 16_000.0;
    const FLOOR: f32 = -90.0;
    const TOP: f32 = -15.0;

    fn new() -> Self {
        Self {
            fft: realfft::RealFftPlanner::<f32>::new().plan_fft_forward(SCOPE_FFT),
            db: [0, 1].map(|_| vec![Self::FLOOR; Self::POINTS]),
        }
    }

    fn freq(i: f32) -> f32 {
        Self::F0 * (Self::F1 / Self::F0).powf(i / (Self::POINTS - 1) as f32)
    }

    fn update(&mut self, tail: &[Vec<f32>; 2], dt: f32) {
        for (x, shown) in tail.iter().zip(&mut self.db) {
            if x.len() < SCOPE_FFT {
                shown.fill(Self::FLOOR);
                continue;
            }
            let n = SCOPE_FFT as f32;
            let mut buf: Vec<f32> = x.iter().enumerate().map(|(i, v)| v * (0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / n).cos())).collect();
            let mut spec = self.fft.make_output_vec();
            self.fft.process(&mut buf, &mut spec).unwrap();
            for (i, s) in shown.iter_mut().enumerate() {
                let bin = |f: f32| f * n / 48_000.0;
                let a = bin(Self::freq(i as f32 - 0.5)).round() as usize;
                let b = (bin(Self::freq(i as f32 + 0.5)).round() as usize).max(a + 1);
                let m = spec[a..b].iter().map(|c| c.norm_sqr()).fold(0.0f32, f32::max);
                // 0 dB : sinus à pleine échelle (fenêtre de Hann)
                let db = (10.0 * (m * (4.0 / n).powi(2)).max(1e-12).log10()).max(Self::FLOOR);
                *s = if db > *s { *s + (db - *s) * (1.0 - (-dt / 0.04).exp()) } else { (*s - 60.0 * dt).max(db) };
            }
        }
    }

    fn graph(&self, ui: &mut egui::Ui) {
        let r = graph_frame(ui, 96.0, t("Frequencies (low to high)", "Fréquences (graves à aigus)"));
        let p = ui.painter();
        let x = |i: f32| r.left() + r.width() * i / (Self::POINTS - 1) as f32;
        for (f, name) in [(200.0, "200 Hz"), (1000.0, "1 kHz"), (5000.0, "5 kHz")] {
            let i = (f / Self::F0).ln() / (Self::F1 / Self::F0).ln() * (Self::POINTS - 1) as f32;
            p.vline(x(i), r.y_range(), egui::Stroke::new(1.0, LINE));
            p.text(egui::pos2(x(i) + 3.0, r.top()), egui::Align2::LEFT_TOP, name, egui::FontId::proportional(10.0), MUTED);
        }
        for (d, c) in self.db.iter().zip([MIC, ACCENT]) {
            let pts = d
                .iter()
                .enumerate()
                .map(|(i, v)| egui::pos2(x(i as f32), r.bottom() - r.height() * ((v - Self::FLOOR) / (Self::TOP - Self::FLOOR)).clamp(0.0, 1.0)))
                .collect();
            p.add(egui::Shape::line(pts, egui::Stroke::new(1.5, c)));
        }
    }
}

/// Contenu d'une section, aligné sous son titre.
fn body(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new().inner_margin(egui::Margin { left: 0, right: 0, top: 4, bottom: 12 }).show(ui, add);
}

/// Libellé de largeur fixe, aligné à gauche (colonne des noms).
fn fixed_label(ui: &mut egui::Ui, text: impl Into<egui::WidgetText>) -> egui::Response {
    ui.allocate_ui_with_layout(egui::vec2(LABEL_W, 18.0), egui::Layout::left_to_right(egui::Align::Center), |ui| {
        ui.set_min_width(LABEL_W);
        ui.label(text)
    })
    .inner
}

// Palette « crayon dans la bouche » : fond prune de la gorge, traits crème, accent miel.
const SURFACE: egui::Color32 = egui::Color32::from_rgb(112, 48, 80);
const LINE: egui::Color32 = egui::Color32::from_rgb(128, 66, 94);
const TEXT: egui::Color32 = egui::Color32::from_rgb(255, 241, 226);
const MUTED: egui::Color32 = egui::Color32::from_rgb(226, 190, 196);
const ACCENT: egui::Color32 = HONEY;
const ACCENT_TEXT: egui::Color32 = HONEY;
const WARN: egui::Color32 = egui::Color32::from_rgb(255, 176, 128);
const MIC: egui::Color32 = egui::Color32::from_rgb(233, 169, 211);
const SPK: egui::Color32 = egui::Color32::from_rgb(181, 140, 196);
const MUTE: egui::Color32 = egui::Color32::from_rgb(184, 47, 76);
const KNOB: egui::Color32 = egui::Color32::from_rgb(255, 246, 230);
const LABEL_W: f32 = 84.0;
const MIN_H: f32 = 590.0;
/// Hauteur de la barre de titre.
const BAR: f32 = 28.0;

fn apply_style(ctx: &egui::Context) {
    use egui::{Color32 as C, FontId, Stroke, TextStyle};
    ctx.set_theme(egui::ThemePreference::Dark);
    let mut fonts = egui::FontDefinitions::default();
    let mut gras = fonts.families[&egui::FontFamily::Proportional].clone();
    // polices de Windows (arrondies et lisibles) ; celles d'egui prennent le relais si elles manquent
    let dir = std::path::PathBuf::from(std::env::var_os("WINDIR").unwrap_or("C:\\Windows".into())).join("Fonts");
    for (name, file) in [("texte", "segoeui.ttf"), ("gras", "seguisb.ttf")] {
        if let Ok(b) = std::fs::read(dir.join(file)) {
            fonts.font_data.insert(name.into(), Arc::new(egui::FontData::from_owned(b)));
            if name == "gras" {
                gras.insert(0, name.into());
            } else {
                fonts.families.get_mut(&egui::FontFamily::Proportional).unwrap().insert(0, name.into());
            }
        }
    }
    fonts.families.insert(egui::FontFamily::Name("gras".into()), gras);
    ctx.set_fonts(fonts);
    let mut v = egui::Visuals::dark();
    v.panel_fill = NIGHT;
    v.window_fill = C::from_rgb(74, 18, 46);
    v.window_stroke = Stroke::new(1.2, TEXT);
    v.extreme_bg_color = C::from_rgb(64, 14, 38);
    v.faint_bg_color = SURFACE;
    v.selection.bg_fill = C::from_rgb(170, 96, 110);
    v.selection.stroke = Stroke::new(1.5, KNOB);
    v.hyperlink_color = ACCENT_TEXT;
    v.slider_trailing_fill = true;
    v.handle_shape = egui::style::HandleShape::Circle;
    let w = &mut v.widgets;
    let pencil = Stroke::new(1.2, C::from_rgb(255, 226, 200));
    w.noninteractive.bg_fill = THROAT;
    w.noninteractive.weak_bg_fill = THROAT;
    w.noninteractive.bg_stroke = Stroke::new(1.0, LINE);
    w.noninteractive.fg_stroke = Stroke::new(1.0, TEXT);
    for (x, fill, edge) in [(&mut w.inactive, THROAT, pencil), (&mut w.hovered, SURFACE, Stroke::new(1.2, HONEY)), (&mut w.active, SURFACE, Stroke::new(1.5, HONEY)), (&mut w.open, SURFACE, pencil)] {
        x.bg_fill = fill;
        x.weak_bg_fill = fill;
        x.bg_stroke = edge;
        x.fg_stroke = Stroke::new(1.4, TEXT);
    }
    for x in [&mut w.noninteractive, &mut w.inactive, &mut w.hovered, &mut w.active, &mut w.open] {
        x.corner_radius = SKETCH;
        x.expansion = 0.0;
    }
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = egui::vec2(10.0, 8.0);
        s.spacing.button_padding = egui::vec2(11.0, 3.0);
        s.spacing.interact_size.y = 22.0;
        s.spacing.icon_width = 17.0;
        s.spacing.icon_width_inner = 10.0;
        s.spacing.slider_width = 170.0;
        s.spacing.tooltip_width = 320.0; // tient dans la plus petite fenêtre (360)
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
        "It's a miiiii!\r\n==============\r\n\r\n",
        include_str!("../../LICENSE"),
        "\r\n\r\n",
        include_str!("../../packaging/LICENCES.txt"),
        "\r\n\r\n",
        include_str!("../../packaging/THIRD-PARTY-RUST.txt"),
    );
    let path = std::env::temp_dir().join("itsamiiiii-licences.txt");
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
    // essai (NC_FILE, voir engine.rs) : à côté de l'appli déjà lancée
    if std::env::var("NC_FILE").is_err() && !single_instance() {
        return Ok(());
    }
    let hidden = std::env::args().any(|a| a == "--cache");
    let settings = Settings::load();
    set_language(&settings.language);
    if settings.autostart {
        repair_autostart();
    }
    let shared = Arc::new(Shared::default());
    shared.apply(&settings);
    let sup = Arc::new(Mutex::new(Supervisor { want: settings.clone(), restart: false }));
    supervise(sup.clone(), shared.clone());

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title(title())
            .with_inner_size([momo::W, momo::H + BAR])
            .with_decorations(false)
            .with_transparent(true)
            .with_has_shadow(false)
            .with_min_inner_size([momo::W, MIN_H])
            .with_max_inner_size([momo::W, 2000.0])
            .with_maximize_button(false)
            .with_resizable(true)
            .with_visible(!hidden)
            .with_icon(icon_image(true, false)),
        ..Default::default()
    };
    eframe::run_native(
        "noiseCanceller",
        options,
        Box::new(move |cc| {
            apply_style(&cc.egui_ctx);
            strip_frame(cc);
            let (tx, rx) = channel();
            let menu = Menu::new();
            let open = MenuItem::new(t("Open the panel", "Ouvrir le panneau"), true, None);
            let toggle = CheckMenuItem::new(t("Active", "Actif"), true, settings.enabled, None);
            let mute = CheckMenuItem::new(t("Microphone muted", "Micro coupé"), true, settings.muted, None);
            let quit = MenuItem::new(t("Quit", "Quitter"), true, None);
            menu.append_items(&[&open, &toggle, &mute, &PredefinedMenuItem::separator(), &quit]).unwrap();
            let tray = TrayIconBuilder::new()
                .with_tooltip(title())
                .with_icon(tray_icon(settings.enabled, settings.muted))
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
            let (open_id, toggle_id, mute_id, quit_id) = (open.id().clone(), toggle.id().clone(), mute.id().clone(), quit.id().clone());
            MenuEvent::set_event_handler(Some(Arc::new(move |e: MenuEvent| {
                let ev = if e.id == open_id {
                    UiEvent::Show
                } else if e.id == toggle_id {
                    UiEvent::Toggle
                } else if e.id == mute_id {
                    UiEvent::Mute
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
                fitted: false,
                momo: Momo::default(),
                trouble: String::new(),
                levels: [-100.0; 3],
                listen_mode: LISTEN_PROCESSED,
                spectrum: Spectrum::new(),
                enroll_msg: String::new(),
                voices: profile::list(),
                forgetting: None,
                trainer: Trainer::default(),
                shown: (settings.enabled, settings.muted),
                settings,
                shared,
                sup,
                events: rx,
                tray,
                open_item: open,
                toggle_item: toggle,
                mute_item: mute,
                quit_item: quit,
                mics: Vec::new(),
                outs: Vec::new(),
            };
            app.refresh_devices();
            Ok(Box::new(app))
        }),
    )
}
