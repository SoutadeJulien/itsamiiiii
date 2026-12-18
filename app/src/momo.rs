//! Momo, le visage de l'appli : sa bouche contient les réglages, ses dents sont les onglets.
//! Dessiné en tracés (syntaxe SVG) dans un repère de 470 points de large.
use nc_app::i18n::t;
use eframe::egui::{self, pos2, vec2, Align2, Color32, FontFamily, FontId, Painter, Pos2, Rect, Shape, Stroke, Vec2};

pub const W: f32 = 470.0;
/// Hauteur d'origine ; les pattes et le micro restent collés au bas de la fenêtre si elle change.
pub const H: f32 = 790.0;
/// Rayon des coins de la fenêtre.
pub const ROUND: f32 = 46.0;
pub const TEETH: usize = 6;

const CX: f32 = W / 2.0;
/// Haut des dents au repos, hauteur d'une dent, creux de la lèvre au milieu.
const TOP: f32 = 212.0;
const TOOTH: f32 = 50.0;
const CURVE: f32 = 15.0;
const HALF: f32 = CX - 22.0;
const ROW: f32 = HALF - 26.0;
const TONGUE: f32 = 50.0;
const CHIN: f32 = 12.0;

const fn rgb(v: u32) -> Color32 {
    Color32::from_rgb((v >> 16) as u8, (v >> 8) as u8, v as u8)
}
pub const INK: Color32 = rgb(0x2B1426);
pub const NIGHT: Color32 = rgb(0x3F3270);
pub const CREAM: Color32 = rgb(0xFFF1DC);
pub const HONEY: Color32 = rgb(0xFFD451);
pub const THROAT: Color32 = rgb(0x5A1638);
const FUR: Color32 = rgb(0xFFB98A);
const FUR_DARK: Color32 = rgb(0xEE9463);
const PINK: Color32 = rgb(0xFF8FA0);

/// Police grasse des titres et des dents.
pub fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("gras".into()))
}

/// Place d'un tracé : déplacement, échelle, puis rotation autour de l'origine (degrés).
#[derive(Clone, Copy)]
struct At(Vec2, Vec2, f32);

impl At {
    fn map(&self, p: Pos2) -> Pos2 {
        let (s, c) = self.2.to_radians().sin_cos();
        pos2(self.0.x + self.1.x * (p.x * c - p.y * s), self.0.y + self.1.y * (p.x * s + p.y * c))
    }
}

/// Lit un tracé SVG (M L H V Q C Z, absolus ou relatifs) et l'aplatit en lignes : (points, fermé).
fn parse(d: &str) -> Vec<(Vec<Pos2>, bool)> {
    let b = d.as_bytes();
    let (mut i, mut cmd, mut cur) = (0, b'M', Pos2::ZERO);
    let mut out: Vec<(Vec<Pos2>, bool)> = Vec::new();
    while i < b.len() {
        if b[i].is_ascii_alphabetic() {
            cmd = b[i];
            i += 1;
            if cmd.eq_ignore_ascii_case(&b'Z') {
                if let Some(p) = out.last_mut() {
                    p.1 = true;
                    cur = p.0[0];
                }
            }
            continue;
        }
        if b[i] == b' ' || b[i] == b',' {
            i += 1;
            continue;
        }
        let mut num = || {
            while i < b.len() && (b[i] == b' ' || b[i] == b',') {
                i += 1;
            }
            let start = i;
            i += 1;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            d[start..i].parse::<f32>().unwrap_or(0.0)
        };
        let base = if cmd.is_ascii_lowercase() { cur.to_vec2() } else { Vec2::ZERO };
        let up = cmd.to_ascii_uppercase();
        let end = match up {
            b'H' => pos2(num() + base.x, cur.y),
            b'V' => pos2(cur.x, num() + base.y),
            b'Q' | b'C' => {
                let mut k = [Pos2::ZERO; 3];
                let n = if up == b'Q' { 2 } else { 3 };
                for p in &mut k[..n] {
                    *p = pos2(num(), num()) + base;
                }
                // une courbe du 2e degré est un cas particulier du 3e
                let (c1, c2, e) = if n == 2 { (cur + (k[0] - cur) * (2.0 / 3.0), k[1] + (k[0] - k[1]) * (2.0 / 3.0), k[1]) } else { (k[0], k[1], k[2]) };
                if let Some(p) = out.last_mut() {
                    for s in 1..12 {
                        let (a, u) = (s as f32 / 12.0, 1.0 - s as f32 / 12.0);
                        let v = cur.to_vec2() * (u * u * u) + c1.to_vec2() * (3.0 * u * u * a) + c2.to_vec2() * (3.0 * u * a * a) + e.to_vec2() * (a * a * a);
                        p.0.push(v.to_pos2());
                    }
                }
                e
            }
            _ => pos2(num(), num()) + base,
        };
        if up == b'M' {
            out.push((Vec::new(), false));
            cmd = if cmd == b'm' { b'l' } else { b'L' };
        }
        if let Some(p) = out.last_mut() {
            p.0.push(end);
        }
        cur = end;
    }
    out
}

/// Découpe un polygone simple (même creux) en triangles.
fn triangulate(p: &[Pos2]) -> Vec<[u32; 3]> {
    let cross = |a: Pos2, b: Pos2, c: Pos2| (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    let area: f32 = (0..p.len()).map(|i| (p[i], p[(i + 1) % p.len()])).map(|(a, b)| a.x * b.y - b.x * a.y).sum();
    let s = area.signum();
    let mut left: Vec<usize> = (0..p.len()).collect();
    let mut out = Vec::with_capacity(p.len());
    while left.len() > 2 {
        let n = left.len();
        let ear = (0..n).find(|&i| {
            let (a, b, c) = (left[(i + n - 1) % n], left[i], left[(i + 1) % n]);
            s * cross(p[a], p[b], p[c]) >= 0.0
                && left.iter().all(|&k| {
                    let q = p[k];
                    q == p[a] || q == p[b] || q == p[c] || !(s * cross(p[a], p[b], q) >= 0.0 && s * cross(p[b], p[c], q) >= 0.0 && s * cross(p[c], p[a], q) >= 0.0)
                })
        });
        let Some(i) = ear else { break };
        out.push([left[(i + n - 1) % n] as u32, left[i] as u32, left[(i + 1) % n] as u32]);
        left.remove(i);
    }
    out
}

/// Épaisseur des traits par rapport au dessin d'origine.
const LIGHT: f32 = 0.65;

/// Pinceau : le repère de Momo posé dans la fenêtre.
struct Pen<'a> {
    p: &'a Painter,
    at: At,
}

impl Pen<'_> {
    fn moved(&self, dx: f32, dy: f32, sx: f32, sy: f32, deg: f32) -> Pen<'_> {
        let o = self.at.map(pos2(dx, dy));
        Pen { p: self.p, at: At(o.to_vec2(), vec2(self.at.1.x * sx, self.at.1.y * sy), deg) }
    }

    fn path(&self, d: &str, fill: Option<Color32>, stroke: Option<(f32, Color32)>) {
        for (mut pts, closed) in parse(d) {
            pts.dedup_by(|a, b| a.distance(*b) < 0.05);
            let pts: Vec<Pos2> = pts.into_iter().map(|q| self.at.map(q)).collect();
            if let Some(c) = fill {
                let mut m = egui::Mesh::default();
                pts.iter().for_each(|q| m.colored_vertex(*q, c));
                m.indices = triangulate(&pts).concat();
                self.p.add(m);
                if stroke.is_none() {
                    self.p.add(Shape::closed_line(pts.clone(), Stroke::new(1.0, c))); // bord lissé
                }
            }
            if let Some((w, c)) = stroke {
                let w = w * LIGHT;
                if closed {
                    self.p.add(Shape::closed_line(pts, Stroke::new(w, c)));
                } else {
                    for e in [pts.first(), pts.last()].into_iter().flatten() {
                        self.p.circle_filled(*e, w / 2.0, c);
                    }
                    self.p.add(Shape::line(pts, Stroke::new(w, c)));
                }
            }
        }
    }
    fn shape(&self, d: &str, fill: Color32, w: f32) {
        self.path(d, Some(fill), Some((w, INK)));
    }
    fn line(&self, d: &str, w: f32, c: Color32) {
        self.path(d, None, Some((w, c)));
    }
    fn disc(&self, x: f32, y: f32, r: f32, c: Color32) {
        self.p.circle_filled(self.at.map(pos2(x, y)), r, c);
    }
    fn ring(&self, x: f32, y: f32, r: f32, w: f32) {
        self.p.circle_stroke(self.at.map(pos2(x, y)), r, Stroke::new(w * LIGHT, INK));
    }
    fn oval(&self, x: f32, y: f32, rx: f32, ry: f32, c: Color32) {
        self.p.add(Shape::ellipse_filled(self.at.map(pos2(x, y)), vec2(rx, ry), c));
    }
}

/// Ce que Momo exprime.
#[derive(Clone, Copy, Default)]
pub struct Mood {
    pub asleep: bool,
    pub muted: bool,
    /// Ta voix passe (0 à 1).
    pub voice: f32,
}

/// Animation du visage, d'une image à l'autre.
#[derive(Default)]
pub struct Momo {
    /// Sections ouvertes (lissé), et ouverture de la bouche (0 à 1), avec leur vitesse.
    count: [f32; 2],
    mouth: [f32; 2],
    voice: f32,
    /// Hauteur du contenu de la bouche à l'image précédente.
    pub content: f32,
    /// Instant du dernier clic sur son visage.
    poked: Option<f64>,
}

/// Géométrie de la bouche pour cette image.
pub struct Layout {
    /// Zone cliquable de chaque dent, et zone des réglages.
    pub teeth: [Rect; TEETH],
    pub inside: Rect,
    /// Opacité des réglages (0 : bouche fermée).
    pub fade: f32,
}

fn spring(v: &mut [f32; 2], target: f32, k: f32, damp: f32, dt: f32) {
    v[1] += ((target - v[0]) * k - v[1] * damp) * dt;
    v[0] = (v[0] + v[1] * dt).max(0.0);
}

/// Courbe de la lèvre du haut : dents, gencive et lèvre la suivent toutes.
fn curve(x: f32) -> f32 {
    CURVE * (1.0 - ((x - CX) / (HALF - 14.0)).powi(2))
}

impl Momo {
    pub fn poke(&mut self, now: f64) {
        self.poked = Some(now);
    }

    /// Avance l'animation et dessine tout, sauf le contenu de la bouche. `open` : dents ouvertes ;
    /// `wide` : bouche grande ouverte quoi qu'il arrive ; `note` : nom du micro à choisir ailleurs, dans sa bulle.
    pub fn draw(&mut self, ui: &egui::Ui, rect: Rect, open: [bool; TEETH], forced: bool, wide: bool, mood: Mood, note: &str) -> Layout {
        let (time, dt) = ui.input(|i| (i.time, i.stable_dt.min(0.1)));
        let ms = (time * 1000.0 % 1.0e7) as f32;
        let h = rect.height();
        let room = h - CHIN - TOP - 8.0;
        let n = (open.iter().filter(|o| **o).count()).max(forced as usize);
        let need = (self.content + TOOTH + CURVE + 9.0 + TONGUE + 22.0) / room;
        let steps = [0.0, 0.56, 0.72, 0.83, 0.91, 0.96, 1.0];
        let target = if wide { 1.0 } else if n == 0 { 0.0 } else { need.max(steps[n]).min(1.0) };
        // pas courts : le ressort reste stable même si une image tarde
        for _ in 0..4 {
            spring(&mut self.mouth, target, 150.0, 18.0, dt / 4.0);
            spring(&mut self.count, if wide { 6.0 } else { n as f32 }, 150.0, 16.0, dt / 4.0);
        }
        let goal = if mood.asleep || mood.muted { 0.0 } else { mood.voice };
        self.voice += (goal - self.voice) * (1.0 - (-dt / if goal > self.voice { 0.06 } else { 0.25 }).exp());
        let (o, f, v) = (self.count[0], self.mouth[0].min(1.0), self.voice);
        let (scream, gum) = (o / 6.0, o.min(1.0));

        let painter = ui.painter_at(rect);
        let pen = Pen { p: &painter, at: At(rect.min.to_vec2(), vec2(1.0, 1.0), 0.0) };
        let low = pen.moved(0.0, h - H, 1.0, 1.0, 0.0);

        // oreilles : dressées quand ta voix passe, basses quand il dort ou que le micro est coupé
        let up = if mood.asleep || mood.muted { -20.0 } else { 2.0 + 34.0 * v + 3.0 * (ms / 700.0).sin() };
        for (x, k) in [(104.0, 0.8), (366.0, -0.8)] {
            let e = pen.moved(x, 132.0, k, 0.8, up);
            e.shape("M14 34C-30 46-112 40-128 2C-140-44-84-66-42-44C-14-30 14-18 26-4Z", FUR, 7.0);
            e.path("M-8 20C-40 28-96 22-106 0C-112-28-76-42-46-28C-24-18-6-8 0 0Z", Some(PINK), None);
            e.line("M-96 6q14 4 22-4M-84-14q12 6 22 0", 4.0, rgb(0xE56F84));
        }
        // corps
        let body = format!(
            "M{r} {b}C18 {b} 4 {m} 4 {k}V262C4 206 36 186 54 144C78 86 146 56 214 54L206 38L226 48L234 28L244 48L264 38L256 54C324 56 392 86 416 144C434 186 466 206 466 262V{k}C466 {m} 452 {b} {s} {b}Z",
            b = h - 4.0,
            m = h - 18.0,
            k = h - ROUND,
            r = ROUND,
            s = W - ROUND
        );
        pen.path(&body, Some(FUR), None);
        let belly = painter.with_clip_rect(rect.with_max_y(rect.bottom() - 4.0));
        Pen { p: &belly, at: low.at }.oval(235.0, 742.0, 168.0, 120.0, rgb(0xFFE6CC));
        for (x, y) in [(60.0, 450.0), (408.0, 440.0), (84.0, 530.0), (392.0, 520.0), (48.0, 600.0), (424.0, 610.0)] {
            low.line(&format!("M{} {y}q4 10 8 0q4 10 8 0", x - 8.0), 4.0, FUR_DARK);
        }
        // le micro qu'il serre contre lui
        low.shape("M208 640H262L254 770H216Z", rgb(0x5B4B9A), 6.0);
        low.disc(235.0, 602.0, 50.0, rgb(0xC9BFEA));
        low.line("M200 578Q235 596 270 578M190 602Q235 622 280 602M200 628Q235 644 270 628M216 558Q206 602 216 646M254 558Q264 602 254 646", 3.0, rgb(0x8F80C4));
        low.ring(235.0, 602.0, 50.0, 6.0);
        low.shape("M196 638H274V656H196Z", HONEY, 5.0);
        // les bras s'arrêtent au contour du corps, redessiné ensuite par-dessus leur coupe
        let inside = painter.with_clip_rect(Rect::from_x_y_ranges(rect.left() + 4.0..=rect.left() + W - 4.0, rect.y_range()));
        let arms = Pen { p: &inside, at: low.at };
        arms.shape("M-10 640C60 640 120 660 196 690C222 702 216 736 190 734C120 730 60 720-10 730Z", FUR, 7.0);
        arms.shape("M480 660C410 660 350 676 276 704C250 716 258 748 284 746C350 742 410 736 480 746Z", FUR, 7.0);
        low.line("M198 704l12 4M196 718l12 2M274 720l-12 4M276 734l-12 2", 4.0, INK);
        pen.line(&body, 7.0, INK);
        // Scotché ou endormi, il ne parle pas ; fenêtre très basse, la bulle cacherait son micro.
        if !note.is_empty() && !mood.muted && !mood.asleep && o < 0.5 && h > H - 90.0 {
            bubble(&pen, note);
        }

        // visage
        let shake = if scream > 0.6 && !mood.asleep { (ms / 35.0).sin() * 1.5 } else { 0.0 };
        let face = pen.moved(shake, 0.0, 1.0, 1.0, 0.0);
        for x in [84.0, 386.0] {
            face.oval(x, 168.0, 22.0, 12.0, rgb(0xFF8D8E));
        }
        let mouse = ui.input(|i| i.pointer.latest_pos());
        for x in [158.0, 312.0] {
            eye(&face, x, 124.0, ms, scream, mood, mouse);
        }
        let (sad, lift) = (if mood.muted { 8.0 } else { 0.0 }, 8.0 * scream + 6.0 * v);
        for (a, b, c) in [(126.0, 146.0, 172.0), (344.0, 324.0, 298.0)] {
            face.line(&format!("M{a} {}Q{b} {} {c} {}", 72.0 + sad - lift, 62.0 - lift, 62.0 - sad - lift), 8.0, INK);
        }
        face.shape("M220 152Q235 144 250 152Q252 164 235 172Q218 164 220 152Z", rgb(0x7A2F4A), 5.0);
        face.line("M227 153q5-3 10-3", 3.0, Color32::WHITE);

        // bouche
        let lip = TOP - 17.0 * gum;
        let bot = TOP + 8.0 + (h - CHIN - TOP - 8.0) * f;
        let depth = bot - lip;
        let lip_d = format!("M{} {lip} Q{CX} {} {} {lip}", CX - HALF + 14.0, lip + 2.0 * CURVE, CX + HALF - 14.0);
        let tongue = bot - (depth * 0.17).min(TONGUE);
        if o > 0.04 {
            let (r, k) = ((depth * 0.45).min(70.0), lip + (depth * 0.4).min(26.0));
            let (a, b) = (HALF * 0.975, HALF * 0.95);
            let d = format!(
                "{lip_d} Q{} {} {} {k} L{} {} Q{} {bot} {} {bot} L{} {bot} Q{} {bot} {} {} L{} {k} Q{} {} {} {lip}Z",
                CX + HALF + 3.0, lip - 5.0, CX + HALF, CX + a, bot - r, CX + b, CX + b - r, CX - b + r, CX - b, CX - a, bot - r, CX - HALF, CX - HALF - 3.0, lip - 5.0, CX - HALF + 14.0
            );
            pen.path(&d, Some(THROAT), None);
            let (w, g) = ((ms / 90.0).sin() * 3.0 * scream, 149.0);
            pen.shape(
                &format!(
                    "M{} {bot} C{} {} {} {} {} {} C{} {} {} {} {} {bot}Z",
                    CX - g, CX - g * 1.1, tongue - 6.0 + w, CX - g * 0.3, tongue - 12.0 - w, CX + w, tongue + 9.0, CX + g * 0.3, tongue - 12.0 + w, CX + g * 1.1, tongue - 6.0 - w, CX + g
                ),
                rgb(0xFF7B93),
                4.0,
            );
            if depth > 120.0 {
                pen.line(&format!("M{} {} Q{} {} {CX} {}", CX + w, tongue + 18.0, CX + 3.0, tongue + 28.0, bot - 8.0), 5.0, rgb(0xD6506C));
            }
            pen.line(&d, 8.0, INK);
        }
        // dents
        let tw = 2.0 * ROW / TEETH as f32;
        let mut teeth = [Rect::NOTHING; TEETH];
        for (i, rect) in teeth.iter_mut().enumerate() {
            let l = CX - ROW + i as f32 * tw;
            let (r, m) = (l + tw, l + tw / 2.0);
            let extra = [-1.0, 1.0, 3.0, 3.0, 0.0, -2.0][i] + if open[i] { 5.0 } else { 0.0 };
            let b = TOP + curve(m) + TOOTH + extra;
            pen.shape(
                &format!(
                    "M{} {} L{} {} Q{} {b} {} {} Q{m} {} {} {b} Q{} {} {} {} L{} {}Z",
                    l + 1.0, TOP + curve(l) - 1.0, l + 2.5, b - 16.0, l + 3.0, l + 17.0, b + 0.5, b + 2.5, r - 17.0, r - 3.0, b - 0.5, r - 2.5, b - 13.0, r - 1.0, TOP + curve(r) - 1.0
                ),
                if open[i] { HONEY } else { rgb(0xFFF6E6) },
                3.5,
            );
            *rect = Rect::from_min_max(pen.at.map(pos2(l, TOP + curve(m))), pen.at.map(pos2(r, b)));
        }
        // gencive
        if gum > 0.05 {
            let low = |x: f32| TOP + curve(x) + 12.0 * gum - 3.0;
            let (l, r) = (CX - ROW, CX + ROW);
            let mut d = format!("M{} {} Q{} {} {l} {}", l - 13.0, lip + curve(l - 13.0) + 2.0, l - 6.0, low(l), low(l));
            for i in 0..TEETH {
                let a = l + i as f32 * tw;
                let (m, b) = (a + tw / 2.0, a + tw);
                let y = TOP + curve(m) - 4.0;
                d += &format!(" Q{} {y} {m} {y} Q{} {y} {b} {}", a + 4.0, b - 4.0, low(b));
            }
            d += &format!(" Q{} {} {} {}", r + 6.0, low(r), r + 13.0, lip + curve(r + 13.0) + 2.0);
            let mut mesh = egui::Mesh::default();
            for p in &parse(&d)[0].0 {
                mesh.colored_vertex(pen.at.map(pos2(p.x, lip + curve(p.x))), PINK);
                mesh.colored_vertex(pen.at.map(*p), PINK);
            }
            for i in (2..mesh.vertices.len() as u32).step_by(2) {
                mesh.add_triangle(i - 2, i - 1, i);
                mesh.add_triangle(i - 1, i, i + 1);
            }
            painter.add(mesh);
            pen.line(&d, 3.0, INK);
            let y = |k: f32| lip + curve(CX - ROW * k) + 8.0 * gum;
            pen.line(&format!("M{} {} L{} {}", CX - ROW * 0.75, y(0.75), CX - ROW * 0.45, y(0.45)), 3.0, rgb(0xFFC4CC));
        }
        pen.line(&lip_d, 9.0, INK);
        if mood.muted {
            let (x, y, deg, w) = if o < 0.05 { (CX, TOP + TOOTH + 40.0, -3.0, 150.0) } else { (40.0, bot - 22.0, -40.0, 46.0) };
            pen.moved(x, y, 1.0, 1.0, deg).shape(
                &format!("M{} -17l6 6l-6 6l6 5l-6 6l6 6l-3 5H{w}l-6-6l6-6l-6-5l6-6l-6-6l3-5Z", -w),
                rgb(0xE9DFCB),
                5.0,
            );
        }
        if let Some(p) = self.poked.map(|p| (time - p) as f32).filter(|p| *p < 1.4) {
            poked(&pen, p);
        } else {
            self.poked = None;
        }

        let top = TOP + TOOTH + CURVE + 9.0;
        let inside = Rect::from_min_max(pen.at.map(pos2(48.0, top)), pen.at.map(pos2(W - 34.0, (tongue - 6.0).max(top))));
        Layout { teeth, inside, fade: (o * 2.0 - 1.0).clamp(0.0, 1.0) }
    }
}

/// Bulle : le micro à choisir dans les autres applis.
fn bubble(pen: &Pen, mic: &str) {
    pen.shape("M98 352H214L235 324L250 352H372Q392 352 392 372V444Q392 464 372 464H98Q78 464 78 444V372Q78 352 98 352Z", rgb(0xFFF6E6), 6.0);
    let text = |s: &str, y: f32, font: FontId, c: Color32| {
        let mut job = egui::text::LayoutJob::simple_singleline(s.into(), font, c);
        job.wrap = egui::text::TextWrapping::truncate_at_width(270.0);
        let g = pen.p.layout_job(job);
        (pen.at.map(pos2(CX, y)) - g.size() / 2.0, g)
    };
    let (at, g) = text(t("In your apps, choose the microphone", "Dans tes applis, choisis le micro"), 376.0, FontId::proportional(14.0), INK);
    pen.p.galley(at, g, INK);
    let (at, g) = text(mic, 408.0, FontId::new(17.0, egui::FontFamily::Name("gras".into())), INK);
    pen.p.rect(Rect::from_min_size(at, g.size()).expand2(vec2(20.0, 6.0)), 17.0, HONEY, Stroke::new(2.0, INK), egui::StrokeKind::Middle);
    pen.p.galley(at, g, INK);
    let (at, g) = text(t("calls, games, streaming, recording...", "appels, jeux, stream, enregistrement..."), 442.0, FontId::proportional(12.0), rgb(0x7A3F2A));
    pen.p.galley(at, g, INK);
}

/// Grand œil mouillé, qui suit la souris.
fn eye(pen: &Pen, x: f32, y: f32, ms: f32, scream: f32, mood: Mood, mouse: Option<Pos2>) {
    let r = 43.0 * (1.0 + 0.1 * scream);
    if mood.asleep || ms % 3900.0 < 130.0 {
        pen.line(&format!("M{} {}Q{x} {} {} {}", x - 34.0, y + 6.0, y + 30.0, x + 34.0, y + 6.0), 8.0, INK);
        return;
    }
    let look = match mouse.map(|m| m - pen.at.map(pos2(x, y))) {
        Some(d) => d / d.length().max(90.0),
        None => vec2((ms / 1100.0).sin() * 0.7, (ms / 1700.0).cos() * 0.35),
    };
    let (px, py) = (x + look.x * 6.0, y + look.y * 5.0 + if mood.muted { 3.0 } else { 0.0 });
    pen.disc(x, y, r, Color32::WHITE);
    pen.disc(px, py, r * 0.86, rgb(0x4A2438));
    pen.oval(px, py + r * 0.46, r * 0.58, r * 0.32, rgb(0xB4596A));
    pen.disc(px, py, r * 0.46, rgb(0x1D0B18));
    pen.disc(px - r * 0.3, py - r * 0.34, r * 0.27, Color32::WHITE);
    pen.disc(px + r * 0.33, py + r * 0.22, r * 0.12, Color32::WHITE);
    if mood.muted {
        // larmes : bas de l'œil, sous une surface qui ondule
        let mut m = egui::Mesh::default();
        for i in 0..=24 {
            let dx = (i as f32 / 12.0 - 1.0) * r * 0.82;
            let under = (r * r - dx * dx).sqrt();
            let top = (r * 0.5 + 2.0 * (ms / 220.0 + dx / 9.0).sin()).min(under);
            let c = Color32::from_rgba_unmultiplied(158, 227, 255, 220);
            m.colored_vertex(pen.at.map(pos2(x + dx, y + top)), c);
            m.colored_vertex(pen.at.map(pos2(x + dx, y + under)), c);
            if i > 0 {
                let k = 2 * i as u32;
                m.add_triangle(k - 2, k - 1, k);
                m.add_triangle(k - 1, k, k + 1);
            }
        }
        pen.p.add(m);
    }
    pen.ring(x, y, r, 6.0);
}

/// Réaction à une caresse : des cœurs et une bulle.
fn poked(pen: &Pen, p: f32) {
    for i in 0..3 {
        let k = i as f32;
        let h = pen.moved(90.0 + k * 38.0, 150.0 - p * 80.0 - k * 14.0, 1.0 - p * 0.3, 1.0 - p * 0.3, 0.0);
        h.shape("M0 8C-18-6-12-22 0-12C12-22 18-6 0 8Z", rgb(0xE8506A), 3.0);
    }
    let s = (p * 6.0).min(1.0);
    let b = pen.moved(352.0, 92.0, s, s, -4.0);
    b.shape("M-78-24Q-80-34-62-34H62Q80-34 78-22V12Q78 24 62 24H-28L-52 44L-48 24H-62Q-80 24-78 12Z", Color32::WHITE, 5.0);
    if s >= 1.0 {
        pen.p.text(b.at.map(pos2(0.0, -5.0)), Align2::CENTER_CENTER, t("It's you!", "C'est toi !"), bold(21.0), INK);
    }
}

/// Icônes des dents et des boutons (carré de 24).
#[derive(Clone, Copy)]
pub enum Icon {
    Levels,
    Headphones,
    Mic,
    MicOff,
    Filters,
    Plug,
    Gear,
    Volume,
    Check,
}

pub fn icon(p: &Painter, center: Pos2, size: f32, i: Icon, c: Color32) {
    let k = size / 24.0;
    let pen = Pen { p, at: At(center.to_vec2() - vec2(12.0, 12.0) * k, vec2(k, k), 0.0) };
    let mic = "M8.5 6.5C8.5 2 15.5 2 15.5 6.5V11.5C15.5 16 8.5 16 8.5 11.5ZM5.5 11C5.5 19.5 18.5 19.5 18.5 11M12 18V21";
    let d = match i {
        Icon::Levels => "M5 20V12M12 20V5M19 20V9",
        Icon::Headphones => "M4 15V13C4 2.5 20 2.5 20 13V15M4 15H7V20H4ZM17 15H20V20H17Z",
        Icon::Mic | Icon::MicOff => mic,
        Icon::Filters => "M4 7H13M17 7H20M4 17H7M11 17H20M15 5V9M9 15V19",
        Icon::Plug => "M9 3V8M15 3V8M6 8H18V12C18 20 6 20 6 12ZM12 18V21",
        Icon::Gear => "M12 3V6M12 18V21M3 12H6M18 12H21M5.6 5.6L7.8 7.8M16.2 16.2L18.4 18.4M18.4 5.6L16.2 7.8M7.8 16.2L5.6 18.4M15.5 12C15.5 16.7 8.5 16.7 8.5 12C8.5 7.3 15.5 7.3 15.5 12Z",
        Icon::Volume => "M4 9V15H8L12 19V5L8 9ZM16 9Q19 12 16 15",
        Icon::Check => "M4 13L9.5 18.5L20 6.5",
    };
    pen.line(d, if matches!(i, Icon::Check) { 3.6 } else { 2.4 } * k, c);
    if matches!(i, Icon::MicOff) {
        pen.line("M4 3L20 21", 2.4 * k, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_relative_and_implicit_commands() {
        let p = parse("M-10 640C60 640 120 660 196 690l6 6l-6-6H0v-5Z");
        assert_eq!(p.len(), 1);
        assert!(p[0].1);
        assert_eq!(*p[0].0.last().unwrap(), pos2(0.0, 685.0));
        assert_eq!(parse("M0 0L1 1M2 2q4 10 8 0q4 10 8 0")[1].0.last(), Some(&pos2(18.0, 2.0)));
    }

    #[test]
    fn triangles_cover_concave_shapes() {
        // un L : aire 3
        let p = parse("M0 0H2V1H1V2H0Z").remove(0).0;
        let area: f32 = triangulate(&p)
            .iter()
            .map(|t| t.map(|i| p[i as usize]))
            .map(|[a, b, c]| ((b - a).x * (c - a).y - (b - a).y * (c - a).x).abs() / 2.0)
            .sum();
        assert!((area - 3.0).abs() < 1e-4);
    }
}
