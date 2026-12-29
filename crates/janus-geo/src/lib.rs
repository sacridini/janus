//! Janus: layers in other CRSs on the map, the web basemap under it and plane geometry (src/reproject.cpp,
//! src/basemap.cpp, src/geom.cpp).

pub mod attr_expr;
pub mod basemap;
pub mod coords;
pub mod measure;
pub mod ogc;
pub mod ogc_mock;
pub mod paste;
pub mod plane;
pub mod polygon_file;
pub mod profiles;
pub mod reproject;
pub mod vector_style;
pub mod vectors;
pub mod wayback;

pub use basemap::{Basemap, BasemapSource, Placement};
pub use reproject::Reprojection;
