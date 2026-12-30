//! The colormaps of the maps and charts: ImPlot's, Janus' own (NDVI, the classes of its tools) and the widely used
//! ones of colormaps_data.rs (matplotlib's, ColorBrewer's, cmocean's, Crameri's...), all sampled exactly as ImPlot
//! samples them, so that a map has the same colours as in the C++ (and its self-tests the same values).

#[path = "colormaps_data.rs"]
mod data;

/// RGBA in one word, red in the low byte (ImGui's IM_COL32).
const fn rgb(r: u32, g: u32, b: u32) -> u32 {
    0xFF00_0000 | (b << 16) | (g << 8) | r
}

/// A float colour as ImGui stores it (ColorConvertFloat4ToU32).
fn rgbf(r: f32, g: f32, b: f32) -> u32 {
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    rgb(c(r), c(g), c(b))
}

/// What a colormap is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// from low to high
    Sequential,
    /// two ramps from a middle (0 in a map of values across it)
    Diverging,
    /// its ends alike: angles, days of the year
    Cyclic,
    /// a colour per class, no blending
    Qualitative,
    /// Janus' own colours of a tool's classes: each colour has its meaning
    Classes,
}

impl Kind {
    /// As the command line's catalogue says it.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Sequential => "sequential",
            Kind::Diverging => "diverging",
            Kind::Cyclic => "cyclic",
            Kind::Qualitative => "qualitative",
            Kind::Classes => "classes",
        }
    }
}

/// The group a colormap is listed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Group {
    Sequential,
    /// ColorBrewer's sequential maps
    Brewer,
    Diverging,
    Cyclic,
    /// rainbows and the maps of elevation
    Rainbow,
    Qualitative,
    Classes,
}

impl Group {
    pub fn title(self) -> &'static str {
        match self {
            Group::Sequential => "Sequential",
            Group::Brewer => "ColorBrewer sequential",
            Group::Diverging => "Diverging",
            Group::Cyclic => "Cyclic",
            Group::Rainbow => "Rainbow and terrain",
            Group::Qualitative => "Qualitative",
            Group::Classes => "Janus classes",
        }
    }
}

pub struct Colormap {
    pub name: &'static str,
    pub group: Group,
    /// a colour per class, no blending (the Qualitative and Classes kinds)
    pub qualitative: bool,
    keys: Vec<u32>,
}

impl Colormap {
    fn new(name: &'static str, group: Group, keys: Vec<u32>) -> Colormap {
        Colormap { name, group, qualitative: matches!(group, Group::Qualitative | Group::Classes), keys }
    }
}

/// Glasbey's 32 colours, the class maps' of more than 20 classes and the models' and pins' classes: Tableau 10, then
/// each the sRGB colour farthest in CIELAB from all before it (Glasbey et al. 2007's greedy choice, of lightness
/// 30-88 and chroma over 25, on a grid of 8 levels a channel).
pub const GLASBEY: [[u8; 3]; 32] = [
    [31, 119, 180],
    [255, 127, 14],
    [44, 160, 44],
    [214, 39, 40],
    [148, 103, 189],
    [140, 86, 75],
    [227, 119, 194],
    [188, 189, 34],
    [23, 190, 207],
    [0, 0, 248],
    [248, 24, 248],
    [0, 248, 0],
    [24, 88, 56],
    [216, 224, 176],
    [0, 248, 192],
    [0, 80, 232],
    [248, 0, 120],
    [208, 200, 248],
    [104, 96, 0],
    [248, 168, 120],
    [136, 8, 168],
    [144, 16, 80],
    [168, 240, 32],
    [152, 72, 0],
    [248, 120, 136],
    [32, 248, 120],
    [224, 0, 168],
    [96, 176, 128],
    [176, 232, 128],
    [88, 64, 104],
    [192, 136, 0],
    [32, 120, 232],
];

/// ImPlot's colormaps in their order (Deep = 0 ... Greys = 15), then NDVI, Janus' classes, colormaps_data.rs's and
/// Glasbey 32. Projects and old styles may hold an index: only ever add at the end.
pub fn all() -> &'static [Colormap] {
    static ALL: std::sync::OnceLock<Vec<Colormap>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        let c = |name, group, keys: &[u32]| Colormap::new(name, group, keys.to_vec());
        let mut maps = vec![
            c(
                "Deep",
                Group::Qualitative,
                &[
                    rgb(76, 114, 176),
                    rgb(221, 132, 82),
                    rgb(85, 168, 104),
                    rgb(196, 78, 82),
                    rgb(129, 114, 179),
                    rgb(147, 120, 96),
                    rgb(218, 139, 195),
                    rgb(140, 140, 140),
                    rgb(204, 185, 116),
                    rgb(100, 181, 205),
                ],
            ),
            c(
                "Dark",
                Group::Qualitative,
                &[
                    rgb(228, 26, 28),
                    rgb(55, 126, 184),
                    rgb(77, 175, 74),
                    rgb(152, 78, 163),
                    rgb(255, 127, 0),
                    rgb(255, 255, 51),
                    rgb(166, 86, 40),
                    rgb(247, 129, 191),
                    rgb(153, 153, 153),
                ],
            ),
            c(
                "Pastel",
                Group::Qualitative,
                &[
                    rgb(251, 180, 174),
                    rgb(179, 205, 227),
                    rgb(204, 235, 197),
                    rgb(222, 203, 228),
                    rgb(254, 217, 166),
                    rgb(255, 255, 204),
                    rgb(229, 216, 189),
                    rgb(253, 218, 236),
                    rgb(242, 242, 242),
                ],
            ),
            c(
                "Paired",
                Group::Qualitative,
                &[
                    // (ImPlot has 66 for the 166 of ColorBrewer)
                    rgb(166, 206, 227),
                    rgb(31, 120, 180),
                    rgb(178, 223, 138),
                    rgb(51, 160, 44),
                    rgb(251, 154, 153),
                    rgb(227, 26, 28),
                    rgb(253, 191, 111),
                    rgb(255, 127, 0),
                    rgb(202, 178, 214),
                    rgb(106, 61, 154),
                    rgb(255, 255, 153),
                    rgb(177, 89, 40),
                ],
            ),
            c(
                "Viridis",
                Group::Sequential,
                &[
                    rgb(68, 1, 84),
                    rgb(72, 36, 117),
                    rgb(65, 68, 135),
                    rgb(53, 95, 141),
                    rgb(42, 120, 142),
                    rgb(33, 145, 140),
                    rgb(34, 168, 132),
                    rgb(68, 191, 112),
                    rgb(122, 209, 81),
                    rgb(189, 223, 38),
                    rgb(253, 231, 37),
                ],
            ),
            c(
                "Plasma",
                Group::Sequential,
                &[
                    rgb(13, 8, 135),
                    rgb(65, 4, 157),
                    rgb(106, 0, 168),
                    rgb(143, 13, 164),
                    rgb(177, 42, 144),
                    rgb(204, 71, 120),
                    rgb(225, 100, 98),
                    rgb(242, 132, 75),
                    rgb(252, 166, 54),
                    rgb(252, 206, 37),
                    rgb(240, 249, 33),
                ],
            ),
            c(
                "Hot",
                Group::Sequential,
                &[
                    rgb(64, 0, 0),
                    rgb(128, 0, 0),
                    rgb(191, 0, 0),
                    rgb(255, 0, 0),
                    rgb(255, 64, 0),
                    rgb(255, 128, 0),
                    rgb(255, 191, 0),
                    rgb(255, 255, 0),
                    rgb(255, 255, 85),
                    rgb(255, 255, 170),
                    rgb(255, 255, 255),
                ],
            ),
            c(
                "Cool",
                Group::Sequential,
                &[
                    rgb(0, 255, 255),
                    rgb(26, 230, 255),
                    rgb(51, 204, 255),
                    rgb(77, 179, 255),
                    rgb(102, 153, 255),
                    rgb(128, 128, 255),
                    rgb(153, 102, 255),
                    rgb(179, 77, 255),
                    rgb(204, 51, 255),
                    rgb(230, 26, 255),
                    rgb(255, 0, 255),
                ],
            ),
            c(
                "Pink",
                Group::Sequential,
                &[
                    rgb(74, 0, 0),
                    rgb(123, 66, 66),
                    rgb(158, 93, 93),
                    rgb(186, 114, 114),
                    rgb(198, 151, 132),
                    rgb(208, 180, 147),
                    rgb(218, 206, 161),
                    rgb(228, 228, 174),
                    rgb(237, 237, 205),
                    rgb(246, 246, 231),
                    rgb(255, 255, 255),
                ],
            ),
            c(
                "Jet",
                Group::Rainbow,
                &[
                    rgb(0, 0, 170),
                    rgb(0, 0, 255),
                    rgb(0, 85, 255),
                    rgb(0, 170, 255),
                    rgb(0, 255, 255),
                    rgb(85, 255, 170),
                    rgb(170, 255, 85),
                    rgb(255, 255, 0),
                    rgb(255, 170, 0),
                    rgb(255, 85, 0),
                    rgb(255, 0, 0),
                ],
            ),
            c(
                "Twilight",
                Group::Cyclic,
                &[
                    rgb(226, 217, 226),
                    rgb(166, 191, 202),
                    rgb(109, 144, 192),
                    rgb(95, 88, 176),
                    rgb(83, 30, 124),
                    rgb(47, 20, 54),
                    rgb(100, 25, 75),
                    rgb(159, 60, 80),
                    rgb(192, 117, 94),
                    rgb(208, 179, 158),
                    rgb(226, 217, 226),
                ],
            ),
            c(
                "RdBu",
                Group::Diverging,
                &[
                    rgb(103, 0, 31),
                    rgb(178, 24, 43),
                    rgb(214, 96, 77),
                    rgb(244, 165, 130),
                    rgb(253, 219, 199),
                    rgb(247, 247, 247),
                    rgb(209, 229, 240),
                    rgb(146, 197, 222),
                    rgb(67, 147, 195),
                    rgb(33, 102, 172),
                    rgb(5, 48, 97),
                ],
            ),
            c(
                "BrBG",
                Group::Diverging,
                &[
                    rgb(84, 48, 5),
                    rgb(140, 81, 10),
                    rgb(191, 129, 45),
                    rgb(223, 194, 125),
                    rgb(246, 232, 195),
                    rgb(245, 245, 245),
                    rgb(199, 234, 229),
                    rgb(128, 205, 193),
                    rgb(53, 151, 143),
                    rgb(1, 102, 94),
                    rgb(0, 60, 48),
                ],
            ),
            c(
                "PiYG",
                Group::Diverging,
                &[
                    rgb(142, 1, 82),
                    rgb(197, 27, 125),
                    rgb(222, 119, 174),
                    rgb(241, 182, 218),
                    rgb(253, 224, 239),
                    rgb(247, 247, 247),
                    rgb(230, 245, 208),
                    rgb(184, 225, 134),
                    rgb(127, 188, 65),
                    rgb(77, 146, 33),
                    rgb(39, 100, 25),
                ],
            ),
            c(
                "Spectral",
                Group::Diverging,
                &[
                    rgb(158, 1, 66),
                    rgb(213, 62, 79),
                    rgb(244, 109, 67),
                    rgb(253, 174, 97),
                    rgb(254, 224, 139),
                    rgb(255, 255, 191),
                    rgb(230, 245, 152),
                    rgb(171, 221, 164),
                    rgb(102, 194, 165),
                    rgb(50, 136, 189),
                    rgb(94, 79, 162),
                ],
            ),
            c("Greys", Group::Sequential, &[rgb(255, 255, 255), rgb(0, 0, 0)]),
            // designed for vegetation indices
            Colormap::new(
                "NDVI",
                Group::Sequential,
                vec![
                    rgbf(0.55, 0.33, 0.14),
                    rgbf(0.80, 0.66, 0.42),
                    rgbf(0.96, 0.91, 0.60),
                    rgbf(0.62, 0.80, 0.36),
                    rgbf(0.22, 0.56, 0.22),
                    rgbf(0.04, 0.30, 0.10),
                ],
            ),
            // CODED's strata: forest, non-forest, degradation, deforestation, disturbance
            Colormap::new(
                "Strata",
                Group::Classes,
                vec![
                    rgbf(0.10, 0.45, 0.18),
                    rgbf(0.85, 0.76, 0.50),
                    rgbf(0.96, 0.55, 0.10),
                    rgbf(0.84, 0.12, 0.12),
                    rgbf(0.55, 0.35, 0.75),
                ],
            ),
            // a monitored pixel's state (EWMACD): stable, disturbed, recovered, gain
            Colormap::new(
                "Monitoring",
                Group::Classes,
                vec![rgbf(0.62, 0.64, 0.60), rgbf(0.84, 0.12, 0.12), rgbf(0.96, 0.66, 0.15), rgbf(0.12, 0.55, 0.30)],
            ),
            // a monitored pixel's alert (S-CCD): stable, change in progress, waiting for a model after a change, no model
            Colormap::new(
                "Alerts",
                Group::Classes,
                vec![rgbf(0.62, 0.64, 0.60), rgbf(0.84, 0.12, 0.12), rgbf(0.96, 0.66, 0.15), rgbf(0.90, 0.90, 0.88)],
            ),
            // emerging hot spots' patterns: none, then new ... historical hot spots (reds), the same cold (blues)
            Colormap::new(
                "Hotspots",
                Group::Classes,
                vec![
                    rgbf(0.78, 0.78, 0.76),
                    rgbf(0.55, 0.00, 0.05),
                    rgbf(0.80, 0.10, 0.10),
                    rgbf(0.95, 0.25, 0.15),
                    rgbf(0.98, 0.45, 0.30),
                    rgbf(0.99, 0.65, 0.50),
                    rgbf(0.95, 0.60, 0.15),
                    rgbf(0.85, 0.40, 0.65),
                    rgbf(0.98, 0.82, 0.78),
                    rgbf(0.03, 0.19, 0.42),
                    rgbf(0.13, 0.40, 0.67),
                    rgbf(0.25, 0.55, 0.85),
                    rgbf(0.42, 0.68, 0.90),
                    rgbf(0.62, 0.80, 0.95),
                    rgbf(0.20, 0.70, 0.70),
                    rgbf(0.50, 0.45, 0.80),
                    rgbf(0.82, 0.90, 0.97),
                ],
            ),
            // a map of change against official alerts: in both, only in the map, only in the alerts
            Colormap::new(
                "Agreement",
                Group::Classes,
                vec![rgbf(0.60, 0.20, 0.75), rgbf(0.15, 0.50, 0.90), rgbf(0.98, 0.55, 0.05)],
            ),
            // the sectors of a change vector (CVA): no change, then darker in all bands (water), turbid water,
            // vegetation gain, visible and NIR up, burn scar, vegetation loss, NIR and SWIR up, brighter in all bands
            Colormap::new(
                "Change sectors",
                Group::Classes,
                vec![
                    rgbf(0.78, 0.78, 0.76),
                    rgbf(0.05, 0.20, 0.55),
                    rgbf(0.45, 0.75, 0.90),
                    rgbf(0.15, 0.62, 0.30),
                    rgbf(0.70, 0.85, 0.35),
                    rgbf(0.55, 0.30, 0.15),
                    rgbf(0.84, 0.12, 0.12),
                    rgbf(0.60, 0.40, 0.75),
                    rgbf(0.98, 0.90, 0.55),
                ],
            ),
            // the direction of a radar change (the omnibus test): none, brightening, darkening, indefinite
            Colormap::new(
                "Change direction",
                Group::Classes,
                vec![rgbf(0.78, 0.78, 0.76), rgbf(0.93, 0.60, 0.10), rgbf(0.15, 0.35, 0.80), rgbf(0.55, 0.30, 0.70)],
            ),
        ];
        let from_hex = |v: &u32| rgb(v >> 16, (v >> 8) & 0xff, v & 0xff);
        maps.extend(
            data::GENERATED
                .iter()
                .map(|&(name, group, keys)| Colormap::new(name, group, keys.iter().map(from_hex).collect())),
        );
        let glasbey = GLASBEY.iter().map(|c| rgb(c[0].into(), c[1].into(), c[2].into())).collect();
        maps.push(Colormap::new("Glasbey 32", Group::Qualitative, glasbey));
        maps
    })
}

pub const VIRIDIS: usize = 4;
pub const PLASMA: usize = 5;
pub const BRBG: usize = 12;

pub fn by_name(name: &str) -> Option<usize> {
    all().iter().position(|c| c.name == name)
}

/// The qualitative colormap a class map of `n` classes takes when its own has fewer colours.
pub fn for_classes(n: usize) -> usize {
    let name = match n {
        0..=12 => "Paired",
        13..=20 => "Tab20",
        _ => "Glasbey 32",
    };
    by_name(name).expect("a colormap of Janus")
}

/// ImPlot's ImMixU32: the two colours blended by s/256, per channel.
fn mix(a: u32, b: u32, s: u32) -> u32 {
    let (af, bf) = (256 - s, s);
    let (al, ah) = (a & 0x00ff00ff, (a & 0xff00ff00) >> 8);
    let (bl, bh) = (b & 0x00ff00ff, (b & 0xff00ff00) >> 8);
    let ml = al.wrapping_mul(af).wrapping_add(bl.wrapping_mul(bf));
    let mh = ah.wrapping_mul(af).wrapping_add(bh.wrapping_mul(bf));
    (mh & 0xff00ff00) | ((ml & 0xff00ff00) >> 8)
}

impl Colormap {
    pub fn kind(&self) -> Kind {
        match self.group {
            Group::Sequential | Group::Brewer | Group::Rainbow => Kind::Sequential,
            Group::Diverging => Kind::Diverging,
            Group::Cyclic => Kind::Cyclic,
            Group::Qualitative => Kind::Qualitative,
            Group::Classes => Kind::Classes,
        }
    }

    /// The colour of class `k` (from 0): the colours again once past them.
    pub fn color(&self, k: usize) -> [u8; 4] {
        self.keys[k % self.keys.len()].to_le_bytes()
    }

    /// The length of ImPlot's table: the keys, or 255 steps between each two of them.
    fn table_len(&self) -> usize {
        if self.qualitative { self.keys.len() } else { 255 * (self.keys.len() - 1) + 1 }
    }

    /// Entry `i` of ImPlot's table, made as it is asked for (a map of 256 keys has 65 026 of them).
    fn entry(&self, i: usize) -> u32 {
        if self.qualitative {
            return self.keys[i];
        }
        let (j, s) = (i / 255, (i % 255) as u32);
        if s == 0 { self.keys[j] } else { mix(self.keys[j], self.keys[j + 1], s) }
    }

    /// The colour at t in [0, 1], as ImPlot's SampleColormap (RGBA bytes).
    pub fn sample(&self, t: f32) -> [u8; 4] {
        let n = self.table_len();
        let i = if self.qualitative {
            ((n as f32 * t) as i32).clamp(0, n as i32 - 1) as usize
        } else {
            ((n - 1) as f32 * t + 0.5) as i32 as usize
        };
        self.entry(i.min(n - 1)).to_le_bytes()
    }

    /// The 256 colours of the map's lookup texture (gpu_gl.cpp, sampleColormap).
    pub fn lut(&self) -> [[u8; 4]; 256] {
        std::array::from_fn(|i| {
            let mut c = self.sample(i as f32 / 255.0);
            c[3] = 255;
            c
        })
    }

    pub fn keys(&self) -> impl Iterator<Item = [u8; 4]> + '_ {
        self.keys.iter().map(|k| k.to_le_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ends_and_middle() {
        let v = &all()[VIRIDIS];
        assert_eq!(v.sample(0.0), [68, 1, 84, 255]);
        assert_eq!(v.sample(1.0), [253, 231, 37, 255]);
        let lut = v.lut();
        assert_eq!(lut[0], [68, 1, 84, 255]);
        assert_eq!(lut[255], [253, 231, 37, 255]);
        // half way between keys 4 and 5 of 11 (table of 2551 colours, index 1275 = key 5)
        assert_eq!(v.sample(0.5), [33, 145, 140, 255]);
        // qualitative: the fifth of five classes, no blending
        assert_eq!(all()[by_name("Strata").unwrap()].sample(0.99), [140, 89, 191, 255]);
    }

    /// The indices are kept in old styles: the maps before colormaps_data.rs's, and its first two, stay where they are.
    #[test]
    fn indices_and_names() {
        let first = [
            "Deep",
            "Dark",
            "Pastel",
            "Paired",
            "Viridis",
            "Plasma",
            "Hot",
            "Cool",
            "Pink",
            "Jet",
            "Twilight",
            "RdBu",
            "BrBG",
            "PiYG",
            "Spectral",
            "Greys",
            "NDVI",
            "Strata",
            "Monitoring",
            "Alerts",
            "Hotspots",
            "Agreement",
            "Change sectors",
            "Change direction",
            "Magma",
            "Inferno",
        ];
        let names: Vec<&str> = all().iter().map(|c| c.name).collect();
        assert_eq!(&names[..first.len()], &first);
        let mut lower: Vec<String> = names.iter().map(|n| n.to_lowercase()).collect();
        lower.sort();
        lower.dedup();
        assert_eq!(lower.len(), names.len(), "two colormaps of one name");
        assert_eq!(
            (VIRIDIS, PLASMA, BRBG),
            (by_name("Viridis").unwrap(), by_name("Plasma").unwrap(), by_name("BrBG").unwrap())
        );
    }

    /// The first, middle and last of some maps against the originals' 256 colours (matplotlib's, cmocean's and
    /// Crameri's tables), within the generator's 4 of 255.
    #[test]
    fn close_to_the_originals() {
        let near = |name: &str, i: usize, want: [u8; 3]| {
            let got = all()[by_name(name).unwrap()].lut()[i];
            let worst = (0..3).map(|c| (i32::from(got[c]) - i32::from(want[c])).abs()).max().unwrap();
            assert!(worst <= 4, "{name}[{i}]: {got:?}, the original {want:?}");
        };
        near("Magma", 0, [0, 0, 4]);
        near("Magma", 64, [81, 18, 124]);
        near("Magma", 128, [183, 55, 121]);
        near("Magma", 255, [252, 253, 191]);
        near("Inferno", 0, [0, 0, 4]);
        near("Inferno", 64, [87, 16, 110]);
        near("Inferno", 128, [188, 55, 84]);
        near("Inferno", 255, [252, 255, 164]);
        near("Cividis", 0, [0, 34, 78]);
        near("Cividis", 64, [67, 78, 108]);
        near("Cividis", 128, [125, 124, 120]);
        near("Cividis", 255, [254, 232, 56]);
        near("Turbo", 0, [48, 18, 59]);
        near("Turbo", 64, [40, 188, 235]);
        near("Turbo", 128, [164, 252, 60]);
        near("Turbo", 255, [122, 4, 3]);
        near("Terrain", 0, [51, 51, 153]);
        near("Terrain", 64, [1, 204, 102]);
        near("Terrain", 128, [254, 254, 152]);
        near("Terrain", 255, [255, 255, 255]);
        near("Coolwarm", 0, [59, 76, 192]);
        near("Coolwarm", 64, [141, 176, 254]);
        near("Coolwarm", 128, [221, 220, 220]);
        near("Coolwarm", 255, [180, 4, 38]);
        near("Blues", 0, [247, 251, 255]);
        near("Blues", 64, [198, 219, 239]);
        near("Blues", 128, [106, 174, 214]);
        near("Blues", 255, [8, 48, 107]);
        near("RdYlGn", 0, [165, 0, 38]);
        near("RdYlGn", 64, [249, 142, 82]);
        near("RdYlGn", 128, [254, 255, 190]);
        near("RdYlGn", 255, [0, 104, 55]);
        near("Batlow", 0, [1, 25, 89]);
        near("Batlow", 64, [34, 96, 97]);
        near("Batlow", 128, [130, 130, 49]);
        near("Batlow", 255, [250, 204, 250]);
        near("Vik", 0, [2, 10, 39]);
        near("Vik", 64, [81, 129, 160]);
        near("Vik", 128, [247, 245, 244]);
        near("Vik", 255, [39, 4, 8]);
        near("Oleron", 0, [18, 27, 63]);
        near("Oleron", 64, [116, 129, 180]);
        near("Oleron", 128, [14, 42, 1]);
        near("Oleron", 255, [252, 252, 228]);
        near("RomaO", 0, [108, 43, 80]);
        near("RomaO", 64, [170, 115, 36]);
        near("RomaO", 128, [205, 244, 206]);
        near("RomaO", 255, [107, 43, 82]);
        near("Thermal", 0, [4, 35, 51]);
        near("Thermal", 64, [86, 59, 156]);
        near("Thermal", 128, [177, 95, 130]);
        near("Thermal", 255, [232, 250, 91]);
        near("Balance", 0, [24, 28, 67]);
        near("Balance", 64, [56, 136, 186]);
        near("Balance", 128, [241, 236, 235]);
        near("Balance", 255, [60, 9, 18]);
        near("Phase", 0, [168, 120, 13]);
        near("Phase", 64, [223, 42, 147]);
        near("Phase", 128, [125, 115, 240]);
        near("Phase", 255, [168, 120, 13]);
        // Oleron's step, from the sea's last colour to the land's first
        let oleron = &all()[by_name("Oleron").unwrap()];
        let (sea, land) = (oleron.lut()[127], oleron.lut()[128]);
        assert!(i32::from(sea[0]) - i32::from(land[0]) > 100, "{sea:?} {land:?}");
    }

    #[test]
    fn the_qualitative_maps_have_their_colours() {
        for (name, n) in [
            ("Tab10", 10),
            ("Tab20", 20),
            ("Set2", 8),
            ("Set3", 12),
            ("Accent", 8),
            ("Dark2", 8),
            ("Okabe-Ito", 8),
            ("Tol bright", 7),
            ("Tol muted", 10),
            ("Glasbey 32", 32),
        ] {
            let c = &all()[by_name(name).unwrap()];
            assert_eq!((c.keys().count(), c.kind()), (n, Kind::Qualitative), "{name}");
            // each class its colour on the map, and the colours again past them
            for k in 0..n {
                assert_eq!(c.sample((k as f32 + 0.5) / n as f32), c.color(k), "{name} {k}");
                assert_eq!(c.color(k + n), c.color(k));
            }
        }
        assert_eq!(all()[by_name("Okabe-Ito").unwrap()].color(7), [0, 0, 0, 255]);
        assert_eq!(all()[by_name("Strata").unwrap()].kind(), Kind::Classes);
        assert_eq!(all()[by_name("Spectral").unwrap()].kind(), Kind::Diverging);
        assert_eq!(all()[by_name("Twilight").unwrap()].kind(), Kind::Cyclic);
        assert_eq!(all()[by_name("Paired").unwrap()].color(0), [166, 206, 227, 255]);
        assert_eq!([12, 13, 21].map(|n| all()[for_classes(n)].name), ["Paired", "Tab20", "Glasbey 32"]);
    }
}
