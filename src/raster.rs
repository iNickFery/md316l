//! A small software renderer: shaded spheres with a depth buffer (drawn at twice the final
//! resolution and averaged down for anti-aliasing), plus flat 2-D drawing with real fonts.

use ab_glyph::{point, Font, FontRef, ScaleFont};

pub type Rgb = [f32; 3];

/// sRGB bytes to linear light.
pub fn lin(r: u8, g: u8, b: u8) -> Rgb {
    [r, g, b].map(|c| (c as f32 / 255.0).powf(2.2))
}

fn mix(a: Rgb, b: Rgb, t: f32) -> Rgb {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn norm(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| x / l)
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Perspective camera orbiting a target point; z is up.
#[derive(Clone, Copy)]
pub struct Camera {
    eye: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    fwd: [f32; 3],
    /// Focal length in pixels.
    f: f32,
    cx: f32,
    cy: f32,
    pub distance: f32,
}

impl Camera {
    /// `scale` is the size in pixels of one Å at the target.
    pub fn orbit(target: [f32; 3], azimuth_deg: f32, elevation_deg: f32, distance: f32, scale: f32, center: (f32, f32)) -> Self {
        let (a, e) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
        let dir = [e.cos() * a.sin(), -e.cos() * a.cos(), e.sin()];
        let eye = std::array::from_fn(|k| target[k] + distance * dir[k]);
        let fwd = dir.map(|x| -x);
        let right = [a.cos(), a.sin(), 0.0];
        let up = [
            right[1] * fwd[2] - right[2] * fwd[1],
            right[2] * fwd[0] - right[0] * fwd[2],
            right[0] * fwd[1] - right[1] * fwd[0],
        ];
        Camera { eye, right, up, fwd, f: scale * distance, cx: center.0, cy: center.1, distance }
    }

    /// Screen position and distance along the viewing direction.
    pub fn project(&self, p: [f32; 3]) -> (f32, f32, f32) {
        let d = [p[0] - self.eye[0], p[1] - self.eye[1], p[2] - self.eye[2]];
        let z = dot(d, self.fwd).max(1.0);
        (self.cx + self.f * dot(d, self.right) / z, self.cy - self.f * dot(d, self.up) / z, z)
    }
}

pub struct Scene {
    pub w: usize,
    pub h: usize,
    color: Vec<Rgb>,
    depth: Vec<f32>,
}

impl Scene {
    /// Dark vertical gradient with a soft central highlight.
    pub fn new(w: usize, h: usize) -> Self {
        let (top, bottom, glow) = (lin(9, 13, 26), lin(20, 28, 48), lin(30, 42, 70));
        let mut color = Vec::with_capacity(w * h);
        for y in 0..h {
            let v = y as f32 / h as f32;
            let base = mix(top, bottom, v);
            for x in 0..w {
                let dx = (x as f32 / w as f32 - 0.5) * 1.7;
                let dy = (v - 0.55) * 1.7;
                let g = (1.0 - (dx * dx + dy * dy)).max(0.0);
                color.push(mix(base, glow, 0.55 * g * g));
            }
        }
        Scene { w, h, color, depth: vec![f32::INFINITY; w * h] }
    }

    /// Shaded sphere of world radius `radius`. Opaque spheres write the depth buffer;
    /// translucent ones (`alpha` < 1) must be drawn afterwards, back to front.
    pub fn sphere(&mut self, cam: &Camera, p: [f32; 3], radius: f32, color: Rgb, alpha: f32, emissive: f32) {
        let (sx, sy, z) = cam.project(p);
        let r = cam.f * radius / z;
        if sx + r < 0.0 || sy + r < 0.0 || sx - r > self.w as f32 || sy - r > self.h as f32 || r < 0.3 {
            return;
        }
        let key = norm([-0.45, 0.65, 0.62]);
        let fill = norm([0.75, -0.1, 0.4]);
        let half = norm([key[0], key[1], key[2] + 1.0]);
        let opaque = alpha >= 0.999;
        let (x0, x1) = ((sx - r).floor().max(0.0) as usize, ((sx + r).ceil() as usize).min(self.w));
        let (y0, y1) = ((sy - r).floor().max(0.0) as usize, ((sy + r).ceil() as usize).min(self.h));
        let inv = 1.0 / r;
        for y in y0..y1 {
            let dy = (y as f32 + 0.5 - sy) * inv;
            let row = y * self.w;
            for x in x0..x1 {
                let dx = (x as f32 + 0.5 - sx) * inv;
                let d2 = dx * dx + dy * dy;
                if d2 >= 1.0 {
                    continue;
                }
                let nz = (1.0 - d2).sqrt();
                let zp = z - radius * nz;
                let i = row + x;
                if zp >= self.depth[i] {
                    continue;
                }
                let n = [dx, -dy, nz];
                let diffuse = 0.20 + 0.78 * dot(n, key).max(0.0) + 0.18 * dot(n, fill).max(0.0);
                let mut s = dot(n, half).max(0.0);
                s *= s; // ^2
                s *= s; // ^4
                s *= s; // ^8
                s *= s; // ^16
                s *= s; // ^32
                let edge = 0.62 + 0.38 * nz.sqrt();
                let shade = (diffuse * edge) * (1.0 - emissive) + emissive * (0.75 + 0.45 * nz);
                let spec = 0.35 * s * (1.0 - 0.6 * emissive);
                let c = [color[0] * shade + spec, color[1] * shade + spec, color[2] * shade + spec];
                if opaque {
                    self.depth[i] = zp;
                    self.color[i] = c;
                } else {
                    self.color[i] = mix(self.color[i], c, alpha);
                }
            }
        }
    }

    /// Additive halo around a point (hidden when an opaque object is clearly in front).
    pub fn glow(&mut self, cam: &Camera, p: [f32; 3], radius: f32, color: Rgb, strength: f32) {
        let (sx, sy, z) = cam.project(p);
        let r = cam.f * radius / z;
        let (x0, x1) = ((sx - r).floor().max(0.0) as usize, ((sx + r).ceil().max(0.0) as usize).min(self.w));
        let (y0, y1) = ((sy - r).floor().max(0.0) as usize, ((sy + r).ceil().max(0.0) as usize).min(self.h));
        for y in y0..y1 {
            for x in x0..x1 {
                let d2 = ((x as f32 + 0.5 - sx).powi(2) + (y as f32 + 0.5 - sy).powi(2)) / (r * r);
                if d2 >= 1.0 {
                    continue;
                }
                let i = y * self.w + x;
                if self.depth[i] < z - 2.0 * radius {
                    continue;
                }
                let k = strength * (1.0 - d2).powi(3);
                for c in 0..3 {
                    self.color[i][c] += color[c] * k;
                }
            }
        }
    }

    /// Straight segment of `width` pixels, depth tested against opaque objects.
    pub fn line(&mut self, cam: &Camera, a: [f32; 3], b: [f32; 3], width: f32, color: Rgb, alpha: f32) {
        let (ax, ay, az) = cam.project(a);
        let (bx, by, bz) = cam.project(b);
        let (dx, dy) = (bx - ax, by - ay);
        let len2 = (dx * dx + dy * dy).max(1e-6);
        let hw = 0.5 * width;
        let steps = (len2.sqrt() / (width.max(1.0) * 4.0)).ceil().max(1.0) as usize;
        // The segment is cut into short pieces so that bounding boxes stay small.
        for s in 0..steps {
            let (t0, t1) = (s as f32 / steps as f32, (s + 1) as f32 / steps as f32);
            let xs = [ax + dx * t0, ax + dx * t1];
            let ys = [ay + dy * t0, ay + dy * t1];
            let x0 = (xs[0].min(xs[1]) - hw).floor().max(0.0) as usize;
            let x1 = ((xs[0].max(xs[1]) + hw).ceil().max(0.0) as usize).min(self.w);
            let y0 = (ys[0].min(ys[1]) - hw).floor().max(0.0) as usize;
            let y1 = ((ys[0].max(ys[1]) + hw).ceil().max(0.0) as usize).min(self.h);
            for y in y0..y1 {
                for x in x0..x1 {
                    let (px, py) = (x as f32 + 0.5 - ax, y as f32 + 0.5 - ay);
                    let t = ((px * dx + py * dy) / len2).clamp(0.0, 1.0);
                    // Each pixel belongs to exactly one piece.
                    if t < t0 || (t >= t1 && s + 1 != steps) {
                        continue;
                    }
                    let d = ((px - t * dx).powi(2) + (py - t * dy).powi(2)).sqrt();
                    if d > hw {
                        continue;
                    }
                    let i = y * self.w + x;
                    if self.depth[i] < az + (bz - az) * t - 0.3 {
                        continue;
                    }
                    self.color[i] = mix(self.color[i], color, alpha);
                }
            }
        }
    }

    /// Averages `factor`×`factor` pixels and writes sRGB bytes into `out` at column `at_x`.
    pub fn resolve(&self, factor: usize, out: &mut Image, at_x: usize) {
        // Table for the linear → sRGB conversion.
        let table: Vec<u8> = (0..4096).map(|i| ((i as f32 / 4095.0).powf(1.0 / 2.2) * 255.0 + 0.5) as u8).collect();
        let n = (factor * factor) as f32;
        for y in 0..self.h / factor {
            for x in 0..self.w / factor {
                let mut sum = [0.0f32; 3];
                for j in 0..factor {
                    for i in 0..factor {
                        let c = self.color[(y * factor + j) * self.w + x * factor + i];
                        for k in 0..3 {
                            sum[k] += c[k].min(1.0);
                        }
                    }
                }
                let o = ((y * out.w) + x + at_x) * 3;
                for k in 0..3 {
                    out.data[o + k] = table[((sum[k] / n) * 4095.0) as usize];
                }
            }
        }
    }
}

// ---------------------------------------------------------------- 2-D drawing

/// 8-bit RGB picture.
pub struct Image {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

pub struct Fonts {
    regular: FontRef<'static>,
    bold: FontRef<'static>,
}

impl Fonts {
    pub fn load() -> Self {
        Fonts {
            regular: FontRef::try_from_slice(include_bytes!("../assets/fonts/Inter-Regular.otf")).expect("embedded font"),
            bold: FontRef::try_from_slice(include_bytes!("../assets/fonts/Inter-SemiBold.otf")).expect("embedded font"),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Align {
    Left,
    Center,
    Right,
}

impl Image {
    pub fn new(w: usize, h: usize) -> Self {
        Image { w, h, data: vec![0; w * h * 3] }
    }

    fn blend(&mut self, x: i64, y: i64, c: [u8; 3], a: f32) {
        if x < 0 || y < 0 || x >= self.w as i64 || y >= self.h as i64 || a <= 0.0 {
            return;
        }
        let o = (y as usize * self.w + x as usize) * 3;
        for k in 0..3 {
            let v = self.data[o + k] as f32;
            self.data[o + k] = (v + (c[k] as f32 - v) * a.min(1.0) + 0.5) as u8;
        }
    }

    /// Rectangle with rounded corners.
    #[allow(clippy::too_many_arguments)]
    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, radius: f32, c: [u8; 3], alpha: f32) {
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
        for py in y.floor() as i64..(y + h).ceil() as i64 {
            for px in x.floor() as i64..(x + w).ceil() as i64 {
                let (fx, fy) = (px as f32 + 0.5, py as f32 + 0.5);
                // Signed distance to the rounded rectangle.
                let qx = (fx - (x + 0.5 * w)).abs() - (0.5 * w - r);
                let qy = (fy - (y + 0.5 * h)).abs() - (0.5 * h - r);
                let d = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r;
                self.blend(px, py, c, alpha * (0.5 - d).clamp(0.0, 1.0));
            }
        }
    }

    pub fn dot(&mut self, x: f32, y: f32, r: f32, c: [u8; 3]) {
        self.rect(x - r, y - r, 2.0 * r, 2.0 * r, r, c, 1.0);
    }

    /// Anti-aliased polyline.
    pub fn polyline(&mut self, p: &[(f32, f32)], width: f32, c: [u8; 3], alpha: f32) {
        if p.len() < 2 {
            return;
        }
        // Coverage is gathered first so that joints are not blended twice.
        let hw = 0.5 * width;
        let min_x = p.iter().map(|q| q.0).fold(f32::INFINITY, f32::min) - hw - 1.0;
        let max_x = p.iter().map(|q| q.0).fold(f32::NEG_INFINITY, f32::max) + hw + 1.0;
        let min_y = p.iter().map(|q| q.1).fold(f32::INFINITY, f32::min) - hw - 1.0;
        let max_y = p.iter().map(|q| q.1).fold(f32::NEG_INFINITY, f32::max) + hw + 1.0;
        let (x0, y0) = (min_x.floor() as i64, min_y.floor() as i64);
        let (bw, bh) = ((max_x.ceil() as i64 - x0).max(1) as usize, (max_y.ceil() as i64 - y0).max(1) as usize);
        let mut cover = vec![0.0f32; bw * bh];
        for s in p.windows(2) {
            let (a, b) = (s[0], s[1]);
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len2 = (dx * dx + dy * dy).max(1e-6);
            let sx = (a.0.min(b.0) - hw - 1.0).floor() as i64;
            let ex = (a.0.max(b.0) + hw + 1.0).ceil() as i64;
            let sy = (a.1.min(b.1) - hw - 1.0).floor() as i64;
            let ey = (a.1.max(b.1) + hw + 1.0).ceil() as i64;
            for y in sy.max(y0)..ey.min(y0 + bh as i64) {
                for x in sx.max(x0)..ex.min(x0 + bw as i64) {
                    let (px, py) = (x as f32 + 0.5 - a.0, y as f32 + 0.5 - a.1);
                    let t = ((px * dx + py * dy) / len2).clamp(0.0, 1.0);
                    let d = (px - t * dx).hypot(py - t * dy);
                    let k = (hw + 0.5 - d).clamp(0.0, 1.0);
                    let cell = &mut cover[(y - y0) as usize * bw + (x - x0) as usize];
                    *cell = cell.max(k);
                }
            }
        }
        for y in 0..bh {
            for x in 0..bw {
                self.blend(x0 + x as i64, y0 + y as i64, c, alpha * cover[y * bw + x]);
            }
        }
    }

    /// Text with its baseline at `y`. Returns the width in pixels.
    #[allow(clippy::too_many_arguments)]
    pub fn text(&mut self, fonts: &Fonts, bold: bool, s: &str, x: f32, y: f32, size: f32, c: [u8; 3], align: Align) -> f32 {
        let font = if bold { &fonts.bold } else { &fonts.regular };
        let scaled = font.as_scaled(size);
        let mut glyphs = Vec::new();
        let mut pen = 0.0;
        let mut previous = None;
        for ch in s.chars() {
            let id = font.glyph_id(ch);
            if let Some(p) = previous {
                pen += scaled.kern(p, id);
            }
            glyphs.push((id, pen));
            pen += scaled.h_advance(id);
            previous = Some(id);
        }
        let start = match align {
            Align::Left => x,
            Align::Center => x - 0.5 * pen,
            Align::Right => x - pen,
        };
        for (id, off) in glyphs {
            let g = id.with_scale_and_position(size, point(start + off, y));
            if let Some(o) = font.outline_glyph(g) {
                let b = o.px_bounds();
                o.draw(|gx, gy, k| self.blend(b.min.x as i64 + gx as i64, b.min.y as i64 + gy as i64, c, k));
            }
        }
        pen
    }
}
