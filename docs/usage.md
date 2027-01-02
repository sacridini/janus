# Using Janus

[README](../README.md) · [Install](install.md) · [Usage](usage.md) · [Building](building.md) · [Architecture](architecture.md)

## What it does

- **Opens** a folder of rasters (1 file = 1 date), a multiband file (1 band = 1
  date), a list of files or a wildcard pattern. Dates are parsed from file names
  or band descriptions (`YYYY-MM-DD`, `YYYYMMDD`, `YYYY_MM`, `YYYY`, `A2001001`, ...).
  A multiband file holding **several bands a date**, date after date, opens as
  such (each date of several bands, see below) when its bands are named
  `<date>_<band>` (`2020-01-15_red`, as Zeit's `save_raster` writes a time x band
  stack), or when a `<name>_dates.csv` next to it (a date a row, from the column
  named Date, as Zeit and cdts write it) has one date for every few bands: 875
  bands and 125 dates are 7 bands a date, named Band 1 to Band 7 without names
  in the file. With a date for every band it dates a file of one band a date.
  A file whose bands have wavelengths (hyperspectral, e.g. EnMAP) opens as a
  **spectrum** (see [Spectra](#spectra-hyperspectral)). A file whose bands each have
  a name that is not a date opens as a **stack of variables**: each band a map of
  its own (its own stretch and classes), picked by name over the map instead of
  played; no temporal statistics, trends or series chart, the value of every band
  under the cursor in Statistics (Display → *A stack of variables* switches it).
  A file of bands with neither dates nor names opens as a series, unless its
  bands' scales are far apart (a stack of metrics: percentages, fractions,
  years): once its overview is read, when at least half of the bands spread
  over less than a tenth of the common range and the widest band's spread is
  50 times the narrowest's or more, it opens again as a stack, with a notice.
  A choice made with the box, or kept in a project, is never overridden.
- **Categorical series** (land cover, masks, classifications): detected when
  the file has a colour table, category names or an attribute table, or when a
  date has only a few whole values. Each class gets the file's colour (or one of
  a qualitative palette) and name, editable in a legend; the chart shows the
  class sequence as steps with class names on the axis, and the statistics show
  the class at the date, the majority class, the number of changes and the last
  change (e.g. *2006: Forest → Pasture*).
- **Several bands per date** (e.g. one Landsat surface-reflectance file per
  date): show any band or a **normalized difference** of two (NDVI, NDMI, NBR...),
  and hide cloudy observations with a **quality band** (Fmask codes, Landsat
  Collection 2 `QA_PIXEL` bits, Sentinel-2 `SCL`, HLS Fmask bits or a 0/1 mask; a band
  named Fmask, QA_PIXEL or SCL is used automatically). By default it masks cloud,
  shadow, cirrus and snow, not water, and you choose the classes (see
  [The quality mask](#the-quality-mask)). Multiband tools such as CCDC read every band. The map
  can show three bands of each date as an **RGB composite** (true colour,
  colour infrared...) while the chart keeps the band or index.
- **Map modes**, all computed on the GPU: value at date, anomaly (value − mean),
  **difference** (value − a reference date: a fixed date or the previous one),
  temporal mean, standard deviation, linear trend (OLS, per year), minimum,
  maximum, amplitude, trend R², **largest drop** (date and magnitude of the
  largest decrease between consecutive valid observations) and a multitemporal
  RGB of three dates. Changing date, colormap or stretch is instant; there is an
  animation player.
- **Pixel series**: approximate (from the overview) as soon as you hover, exact
  (full resolution) once the mouse rests, of the pixel or of the **mean of the
  3 x 3, 5 x 5 or 7 x 7 pixels** around it (*Pixel* in the chart's options:
  radar's speckle falls with the window; kept in the project). Click to drop pins and compare pixels;
  Shift+drag a rectangle for an ROI, or draw a **polygon** (`R`: click its
  vertices or drag a freehand outline; or Alt + click a polygon of a vector
  layer): mean and p10–p90 per date, a box plot per date (p25–p75 box,
  median, whiskers to p10 and p90), a **fan** (p10–p90 and p25–p75 bands, the
  median dashed) or the **density** of every pixel's value at each date (two
  groups of pixels, a half-cleared plot, show as two bands where the mean runs
  between them), of the pixels whose centres are inside.
- **Chart**: from the first date to the last; lines, markers, stems, stairs or
  **bars** (from the mean, or from 0 for anomalies, in the map's anomaly colours
  below and above it); raw values, anomaly, z-score, **seasonal anomaly** (each
  value minus the mean of its calendar month over every year: the seasonal
  cycle taken out, a drought stands out) or **CUSUM** (the running sum of the
  anomalies: a change of slope is a change of level); OLS or Sen trend line per
  series; Y axis locked to the map range if you want; **stripes** under the
  chart (a colour per date of the cursor's, the ROI's or the last pin's series,
  as the map colours it).
- **Statistics** per series: n, mean, median, std, CV, min/max (with date),
  amplitude, OLS slope + R², Sen's slope, largest drop (with date) and, in the
  difference mode, the difference shown on the map (the Mann-Kendall test, with
  autocorrelation corrections, is a Zeit tool).
- **Pixel values**: when the active layer is not a series shown (hidden, a single
  image, a stack of bands), or a run's map is shown over it (a class map just
  made over its series: the view follows the layer on top; a tool's preview
  aside), the chart's panel becomes *Pixel values*: a row per
  layer the map shows (the maps of the runs, single images, the other series at
  their dates), top of the drawing order first, with its value under the cursor
  and at each pin (a class by its name, a year as a year; `*` while a series'
  value is still from its overview), *Copy* as tab-separated text. A row clicked
  (here, or in Layers) is described: its histogram beside the table in the map's
  colours, the cursor and the pins marked on it; in **Statistics**, its pixels
  with a value and their area (hectares, on a projected CRS), minimum, maximum,
  mean, standard deviation and percentiles, and, for whole numbers (classes,
  years), its pixels, percentage and hectares by value (LandTrendr's year of
  detection: the area of each year's loss). Show the series again: the chart
  comes back.
- **Full resolution on zoom**: past the overview resolution, tiles of the visible
  area are read in the background and cached on the GPU (value and difference
  modes; the difference reads the tiles of both dates).
- **Full-resolution cache**: a lossless copy of the whole series in the cache
  folder (an SSD), built in the background; exact series, pins, ROI and detail
  tiles are then read from it, about 1 ms per series even when the files sit on
  a spinning HDD. On by default for series on an HDD (see [Performance](#performance)).
- **Fast**: about 0.15 s from launch to the first frame; the app sleeps when
  nothing changes (a frame costs ~0.3 ms of CPU). The cube overview is cached on
  disk, so reopening a series takes a fraction of a second.
- **Export**: the map as a **PNG** figure (as shown, rendered at 1×, 2× or 4×
  the screen resolution, with the date, a colour bar or class legend, pins and
  the ROI if wanted, on the map's, a white or a transparent background, and for
  a paper a **coordinate grid** (longitude and latitude by the exact transform
  of any CRS, or the layer's own units) with its values at the edges, a **north
  arrow** (leaning by the grid convergence in a projected CRS) and a **title**,
  also in the animation's frames); **Save figure...** on the series chart and on
  Analysis' plots (see [Figures](#figures)); the
  active layer's **values** at the date as a Float32 **GeoTIFF** (visible area
  or whole image, full resolution, same grid and CRS, no data = NaN) and the
  **rendered view** as an RGBA GeoTIFF, both ready for QGIS; **Zeit results** as
  GeoTIFF (e.g. each LandTrendr output: year of detection, magnitude,
  duration...); the **embedding view** shown (principal components,
  similarity, change) as a Float32 GeoTIFF at full resolution; a range of
  dates as an **animation** (GIF, or MP4/WebM through ffmpeg) with the date
  stamp, legend and a scale bar (see [Animation](#animation-gif-mp4-webm)). The export window shows where the file goes (*Save to*: type a path,
  or a name alone for the last export folder, or pick one with **Browse...**;
  it warns before replacing a file). Files are written in the background
  (File → Exports shows progress);
  **Copy CSV** of the cursor, pins and ROI series; **Python...**: a short
  script that reads a pin's or the ROI's series with Zeit's `load_raster` and
  makes the calls of the Zeit tools on the chart, shown in the
  [Python history](#python-history)'s editor.
- **Layers**: open several series at once (e.g. NDVI and NBR of the same area,
  or neighboring scenes). Layers are placed by their georeferencing, can be
  shown/hidden (including the first one), reordered and faded; the chart shows
  the series of the active layer or of every visible layer at the cursor/pins.
- **Layers in any CRS**: a layer in another projection (e.g. UTM 22S next to UTM
  23S, or geographic EPSG:4326 over UTM) or on a rotated grid is reprojected
  onto the active layer's grid on the GPU (nearest neighbour, values unchanged,
  error < 0.02 px). Cursor, pins and ROI use the exact PROJ transformation. The
  ROI applies to every visible layer.
- **Vector layers** (File → Add vector layer, or drop them): field plots,
  samples, parcels... from GeoJSON, Shapefile, GeoPackage, KML, FlatGeobuf or a
  CSV of points, in any CRS, in one drawing order with the series (as in a
  GIS: a vector layer can go under a raster one). A polygon
  becomes the ROI with Alt + click; **Extract series** writes the series of
  every feature (a point's pixel, a polygon's mean) of the active or every
  visible layer to a CSV table. See [Vector layers](#vector-layers).
- **Interpretation** (TimeSync style): go through a vector layer's features
  one by one (`←` / `→`), the map centred on each and its series on the
  chart, and label them with keys `1`–`9`, a date of change (`D`) and notes;
  saved as you go and exported as GeoPackage, GeoJSON, Shapefile or CSV.
- **Basemap** (Layers panel → Basemap): satellite imagery or a map under the
  series, for context. Sources: **Esri World Imagery**, **Sentinel-2 cloudless
  2016** by EOX (CC BY 4.0), **OpenStreetMap**, or your own **XYZ URL**
  (`https://.../{z}/{x}/{y}.png?key=...`, e.g. Google Map Tiles API, MapTiler,
  Planet: with your key and under the provider's terms). Off by default:
  nothing is downloaded until you pick a source, and each session and each
  series opened start with it hidden (the source is remembered; adding a layer
  keeps it) until you show it (its eye in the Layers panel). Only the tiles in view, at the
  screen's zoom level, are read in the background (coarser ones fill in while
  they arrive) and kept in the cache folder; the map never waits for them. It
  is drawn under every layer (lower a layer's opacity to see the ground), on the
  map panels and the swipe (whose comparison can be the basemap alone), and in
  the exports, always with the source's attribution (bottom right). Tiles are
  in Web Mercator and placed on the active layer's grid like a layer in another
  CRS, so the active layer needs a CRS. Offline, the map shows "Basemap
  unavailable (offline)".
- **Map panels side by side** (View → New map view): each panel shows one layer,
  optionally at its own date and in its own display mode (e.g. NDVI next to NBR,
  or 2005 next to 2020 of the same series). All panels show the same area: pan
  or zoom in any of them moves every one; the cursor is mirrored as a cross, and
  pins and the ROI appear in all of them. Panels dock anywhere or go to another
  monitor; they share the loaded data (no extra memory).
- **Swipe** (View → Swipe, `C`): a divider you drag across the map; left of it
  the map as it is, right of it another layer, or the same one at another date
  or in another display mode (picked in a bar above the map).
- **Space-time transect** (Hovmöller): `Ctrl` + drag a line on the map (or `T`,
  then drag); the **Transect** panel shows distance along the line against the
  dates, in the layer's colours (class colours for categorical data), first
  from the overview and then at full resolution. Hover a cell for its distance,
  date and value (marked on the map), click to go to that date; values or
  anomalies; Copy CSV.
- **Analysis panel** (View → Analysis), its tabs:
  - **Dates**: the visible area at **every date side by side** (or the dates of
    the shown date's month, every year), in the layer's colours (Value at date:
    its colormap and range, or its classes), each with its date and the share
    of it that is valid; *valid at least* keeps only the clean dates, *size*
    the small maps' width. A click goes to the date. Clouds, gaps and a change
    are seen at once. Made from the overview, again as the map moves.
  - **Seasonal** (series with several dates a year): the cursor, a pin or the
    ROI mean by day of the year, one line per year (colour = year, the current
    date's year on top) with the mean of all years by month (± 1 standard
    deviation), or a **year × day-of-year heatmap** in the layer's colours;
    the year can start in any month (*Year from*: July, a southern summer's
    crop from October to March seen whole; years named 2019/20).
  - **Classes** (categorical layers): the **share of each class at every date**
    (stacked areas or lines) and the **transitions** between two dates (the
    largest ones, the share of pixels that changed, the full matrix); Copy CSV
    of both. *Flows*: a **Sankey diagram** between two to six dates across
    the panel's width, or *Open in a window* for one as large as you make it
    (a bar per class as tall as its pixels, a few points at least; a ribbon
    per change shaded from the class it left to the one it joined, the pixels
    that kept their class fainter; the outer columns named with their shares;
    hover for the rest), counted a pair of consecutive dates at a time.
    *Other < 0.5%* groups the classes under that share at every date (0.5 to
    5%, or none) as one grey class, its tooltip naming them. *Changes only*
    leaves out the pixels that kept their class: only what changed, at a scale
    of its own (a class that changed nowhere disappears). The wheel zooms on
    the pointer (up to 40x), a drag moves the diagram, a double click (or
    *Fit*) shows it whole; the names follow the part of each bar in view.
  - **Scatter**: two layers, or two dates of one, pixel by pixel in the ROI (or
    the whole image) as a density plot, with the 1:1 line, the least squares
    line, r, R², the mean difference and its RMS; the **trajectory** of the
    cursor, a pin or the ROI mean between the two layers date by date
    (coloured by time, arrows the way it goes: a season's loop, a disturbance
    and its recovery).
  - **Trend test**: whether the trend of a region (the ROI, the visible area or
    the whole image), or of each class of a categorical layer, differs from 0,
    and whether the classes' trends differ, by **PARTS** (Ives et al. 2021,
    the R package remotePARTS): each pixel's AR(1) trend, the spatial
    correlation of the pixels fitted to their residuals, and a GLS of the
    trends in random partitions of the pixels, combined into tests that
    account for the correlation between partitions. The table gives each
    mean trend with its standard error, t and p, the chi-square test of the
    classes, and, for comparison, how many pixels' own tests are significant
    (which is no regional test: neighbours are correlated, and thousands of
    tests run at once). Runs on a thread (seconds to a minute), reading the
    region at full resolution (one pixel in k × k of a large one); Copy CSV.
    A guide with screenshots, the method step by step and how to read the
    results: [Trend test](https://sacridini.github.io/janus/trend-test.html).
  - **Areas**: the **area of each class at every date** of the active series, or
    of each value of a run's map (a map of change years counted **by year**, a
    map of lengths of time in years, such as LandTrendr's duration, **by whole
    years**: 0-1, 1-2...; *Area by value...* in its menu), on the ROI or the whole layer, counted at
    **full resolution**, of the quantity the series shows (its index or expression and the
    quality mask too), in a task (*Count*; also *Areas...* in Classes). Each
    pixel has its true area: the geotransform's in an equal-area projection,
    else its geodesic area on the CRS's ellipsoid (longitudes and latitudes by
    latitude; UTM and other projections by their scale, the note saying how far
    the nominal pixel area is from it, e.g. +0.05%). Bars per date (the classes
    stacked) or per value in **ha, km² or %**, a table of a date (pixels, ha,
    km², %), Copy / Save CSV, and `areas.csv` written in the task's folder. The
    mapped area: Validation gives the adjusted one with its interval.
  - **Zonal**: the last *Zonal statistics over time* run (a vector layer's
    menu) drawn for one feature: the mean and median over the dates with the
    bands from the 10th to the 90th and the 25th to the 75th percentile, or the
    area of each class stacked by date (of each year, a map of change dates).
    The feature picked in the attribute table is followed.
  - **Radar** (a series with VV and VH, or HH and HV): the two polarizations in
    decibels together and, under them on the same dates, their ratio (VV/VH or
    VH/VV, in dB) or the dual-polarization vegetation index (RVI, 4 VH / (VV +
    VH)), at the cursor, a pin or over the ROI. A place of several pixels takes
    each polarization's mean on the linear power first. Copy CSV.

  Classes and scatter count the overview's pixels (what the map shows before
  zooming in), so they are immediate on any series.
- **Files panel**: a folder tree listing only rasters by default; double click
  opens a series as a new layer, right click adds it as a layer or to **Favorites** (listed on
  top, kept between sessions). A folder's tooltip says what it would open as
  ("41 rasters, 1985 to 2025, yearly", from the file names). Whatever is opened
  (from the panel, File → Open, a drop or the command line), the tree goes to
  it. Whatever is opened joins the map as a new layer, as in a GIS (*File → Close
  all* starts again); dropping several files with **Shift** held makes each one a
  layer of its own (*File → Open files as separate layers...* too), without it
  they make one series. In **Layers**, a series unfolded lists its dates: one
  dragged out of it becomes a layer of its own and the series is opened again
  without it; the series' menu *Split into layers* makes every date a layer of
  its own, in a group named after the series, to show several at once. Either
  way the new layers take the series' colours (its ranges and class names too).
- **Detachable panels**: drag any panel out of the main window, e.g. the map on
  a second monitor and the charts on the first.
- **Settings** (File → Settings, `Ctrl+,`): a colour theme (dark, light,
  classic, Janus, Studio, Graphite or Matrix), translucent panels or a
  translucent window (the desktop shows through), the interface font size, and how many CPU threads Janus and Zeit may use (all cores but
  2 by default, so the computer stays responsive during long runs).
- **Zeit tools** ([Zeit](https://github.com/sacridini/zeit-cdts) change detection
  and time-series algorithms): **LandTrendr**, **Mann-Kendall** (with Sen's
  slope; Hamed-Rao, Yue-Wang and seasonal variants), the **AR(1) trend**
  (remotePARTS's REML fit: a t-test of the trend that accounts for the
  series' autocorrelation, what the Trend test tests over a region), **emerging hot spots**
  (the Getis-Ord Gi* of every date and the Mann-Kendall trend of each pixel's Gi*: ESRI's patterns, new,
  consecutive, intensifying, persistent, diminishing, sporadic, oscillating or historical hot or cold
  spot; the Gi* equals R sfdep's), **BFAST**, **BFAST Lite**,
  **BFAST Monitor**, **phenology** (season start/peak/end, length, amplitude),
  **CCDC** (multiband), **CODED** (forest degradation, multiband), the
  **NDFI** (spectral unmixing), **Tmask** (clouds the quality band missed),
  **TWDTW classification** (classes from pins), **SOM** and **k-means clustering** (typical
  trajectories, named by the samples in them), **SNIC segmentation** (segments of alike trajectories, with
  their polygons), the **agreement** of several change maps and **smoothing**
  (Whittaker, Savitzky-Golay; chart only). Each is fitted live on the cursor, pins and ROI series
  (segments, trend lines, break dates, seasons or CCDC models drawn on the chart),
  or run on the whole image, the visible area or an ROI, with the results
  (year of detection, magnitude, slope, p-value, break dates...) shown as map
  layers; the NDFI and the series screened by Tmask open as new layers. Zeit's
  methods are part of Janus — nothing to install, no Python.

### The quality mask

Wherever a quality band masks observations (the series and the map, the charts,
the calculator's `qa()`, the sampling of the machine-learning tools, the STAC series
and composite, and the inputs of coregistration, topographic correction and ImproPhe),
the default masks **cloud, shadow, cirrus and snow**, and the pixels without data.
**Water is not masked**: it hides burned areas that Fmask and Sen2Cor call water,
reservoirs, floods, irrigated rice, rivers that move and the water indices; tick
**Water** when you want it out. You choose the classes with the checkboxes
**Cloud, Shadow, Cirrus, Snow and Water** under the quality rule in the Display
panel (and in the STAC composite); the MCP tools take `qa_mask` on a series and
`composite.mask`, and the command line `--stac-composite METHOD[;yearly][;mask=cloud,shadow,snow|none]`.
Unticking all of them (or `none`) masks only the pixels without data, and has to be
asked for explicitly. It is the same convention as zeit's `zeit.qa_mask` and
`load_raster(qa=)` (zeit-cdts 3.13).

| Class | Landsat `QA_PIXEL` | Sentinel-2 `SCL` | HLS Fmask | Fmask codes |
| --- | --- | --- | --- | --- |
| always (no data) | bit 0 (fill) | 0, 1, 2 | 255 | 255 and codes above 4 |
| cloud | bits 1 (dilated) and 3; the clear bit (6) must be set | 8, 9 | bits 1 and 2 (adjacent) | 4 |
| shadow | bit 4 | 3 | bit 3 | 2 |
| cirrus | bit 2 | 10 | bit 0 | none |
| snow | bit 5 | 11 | bit 4 | 3 |
| water | bit 7 | 6 | bit 5 | 1 |

`SCL` 7 (unclassified) stays clear. The tools with their own cloud logic are not
changed: CCDC, S-CCD, CODED, NDFI and Tmask read the Fmask codes as their original
methods do. Projects saved before open with the new default, and the overview caches
of the series masked by a quality band are rebuilt once. The *Copy Python* scripts that
mask with a quality band need `zeit-cdts>=3.13`.

## Command line

```
jn [options] [input ...]

Inputs:
  folder\             every raster in the folder, 1 file = 1 date
  series.tif          1 multiband file, 1 band = 1 date
  a.tif b.tif ...     several files, 1 file = 1 date
  "ndvi_*.tif"        wildcard pattern (* and ?)
  https://.../cog.tif cloud-optimized GeoTIFFs on the web, read in place (only
  s3://, gs://, az:// the blocks shown are downloaded); several URLs = a series
  clim.nc, data.zarr  NetCDF / Zarr / HDF: a variable's time steps (CF dates);
                      with several variables the window asks which one, or
                      name it: NETCDF:"clim.nc":t2m, ZARR:"data.zarr":/t2m
  plots.gpkg ...      vector files (GeoJSON, Shapefile, GeoPackage, KML, CSV
                      of points) open as vector layers over the series
  work.janus          a project: its layers, styles, view and the rest, as saved

Options:
  --band N            band used when each file is one date (default: 1)
  --budget MB         memory for the cube overview, this run only
                      (default: Settings, 1024)
  --threads N         processing threads, this run only (default: Settings);
                      with --selftest-zeit, Zeit's threads
  --full-res off|hdd|all  the full-resolution cache, this run only (default: Settings): on demand,
                      for series on an HDD, for every series
  -h, --help          show this help
  --version           show the version

Developer options (all of them in jn --help):
  --describe IN       print how IN opens (dates, size, CRS, variables of a
                      NetCDF / Zarr, the series of the centre pixel) and exit
  --profile-tour IN   a fixed tour of IN (overview, cursor series, dates, modes,
                      zoom and pan at full resolution, an ROI), timed stage by stage
  --measure-cache on|off IN  time exact series and ROI from the files, build the
                      overview (and the full-resolution cache if on), time the
                      reads again from the cache
  --selftest-zeit IN  run the Zeit tools end to end on IN without a window
  --selftest-validation  check the sampling design, strata, sample and accuracy
                      estimators (Olofsson et al. 2014)
  --selftest-ui A B [C [D [E [F [G]]]]]  drive the interface frame by frame on
                      the series of tools/make_selftest_data.py
  --shots TOUR IN OUT  a website guide's screenshots (PNGs in OUT): validation,
                      landtrendr, ccdc, coded, bfast, phenology
```

Examples:

```
jn D:\data\ndvi_annual\
jn landsat_stack.tif
jn "S2_*_NDVI.tif" --band 1
jn https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/36/Q/WD/2020/7/S2A_36QWD_20200701_0_L2A/B04.tif
jn era5_t2m.nc
jn NETCDF:"cmip6.nc":tas --band 3     (the 3rd level of a variable with levels)
```

`jn` opens the window and returns the prompt immediately (on Windows `jn.com` is
a small console launcher next to `janus.exe`, the same trick Visual Studio uses with
`devenv.com`; the one on `PATH` is in the install folder's `bin`, alone, so that
Janus's DLLs stay out of other programs' way).

## Command line without a window

For another program (a QGIS plugin, a script), Janus lists and runs Zeit's tools
and its own operations with no window, and answers in JSON on the standard output.
Janus's own plugin for QGIS works this way; `jn qgis install`, or **Help → QGIS
plugin...**, adds it to QGIS ([Install](install.md#in-qgis)).

`jn tools` lists them (id, name, category), Zeit's tools first. `jn tools --json`
prints one object:
`janus` (the version), `protocol` (1), `cores`, `default_threads` (three quarters
of the cores), `categories` in the menu's order, `tools` (each with what it
requires, its parameters and its outputs), `operations` (below) and `colormaps`:
every colormap of Janus by name, each `{"kind": ..., "colours": ["#rrggbb", ...]}`. The kind is
`sequential`, `diverging`, `cyclic`, `qualitative` or `classes` (Janus's own
colours of a tool's classes); a continuous one has 33 colours equally spaced along
it, a qualitative one or a `classes` one its own, class k taking the k-th.

`jn run job.json [--threads N]` runs one. The job takes the arguments of the MCP
server's `run_tool` (below): `tool`, `series`, `params`, `roles`, `window` or
`bbox` or `bbox_lonlat`, `maps`, `coarse`, `input`, `samples`, `vector`, `field`,
`date`, and `output_dir`, which it must name. Relative paths are taken from the
current folder.

Places with a class are `samples`, or a `vector` file (points or polygons) and its
class `field` (also `layer`, and `max_pixels` taken from each polygon, 50): TWDTW
makes its patterns from them (each class's mean series), `unmix` and
`unmix_spectrum` their endmembers (one a class), when `params` has none. `unmix`
takes each band's median over the class's pixels and all the dates, or with
`date` the mean of the pixels at that date; `unmix_spectrum` the mean spectrum.
The quality band's mask applies.

`date` is `"YYYY-MM-DD"` or a year, and names the series' nearest date (a year:
one of its dates, nearest its middle): the map's date, the last by default, which
MNF and the CCDC synthetic image use when their own `date` is 0.

```json
{ "tool": "landtrendr", "series": "D:/data/ndvi_annual", "output_dir": "D:/results/landtrendr",
  "params": { "max_segments": 4 }, "threads": 8 }
```

The threads are `--threads`, else the job's `threads`, else `default_threads`,
never more than the cores. Each line of the answer is an event, in this order:

```
{"event":"start","tool":"landtrendr","name":"LandTrendr","threads":8,"cores":20}
{"event":"progress","share":0.42,"text":"rows 512/1200, ..."}
{"event":"output","id":"yod","name":"...","path":"D:\\results\\landtrendr\\landtrendr_yod.tif","colormap":"Viridis"}
{"event":"done","folder":"D:\\results\\landtrendr","window":[0,0,1200,1200],"seconds":12.3}
```

A series of one file whose bands are one image (not dates) takes
`"one_date": true` (`{"path": ..., "one_date": true}`); a tool that reads bands
(MNF, tasseled cap, NDFI, unmixing...) reads a lone file of several bands without
dates so by itself.

An output also has `unit`, `classes`, `range`, `series`, `vector` and `hidden`
when they apply. A `{"event":"warning","message":...}` tells of what a run left
undone or what went badly without failing (ImproPhe's layers without fine
scenes; an operation's `warnings`, below). A failure ends the lines with
`{"event":"error","message":"..."}` and the exit code 1. To stop a run, end its
process. Read the lines by their `event`, and skip any you do not know. Besides
the results, the folder of a series' run gets `job.json` (what the engine ran) and
the VRTs it read.

### Janus's operations

`operations` are what Janus does besides Zeit's tools: download (CHIRPS, STAC),
prepare a series (regularize, speckle, harmonize, warp, save, build, VRT), the raster
calculator, train and apply a classifier, vectors and tables, tuning a change
tool, official deforestation alerts, field delineation and the two FORCE chains. Each has `id`, `name`, `category`, `description`, `params` and `outputs`. A
job is `{"tool": <id>, "output_dir": ..., <param id>: <value>, ...}`; a dotted id is
a nested key (`composite.method`: `{"composite": {"method": ...}}`), and a key the
operation does not have is an error.

A param has `id`, `label`, `type` and may have `default`, `help`, `unit`, `min`,
`max`, `options`, `labels`, `optional` (may be left out), `advanced` and `when`
(meaningful only when the params named have one of those values; for a `multi`
param: when one of the values is among those chosen). The types are
those of the tools and:

| type | value |
| --- | --- |
| `series` | a path, or `{paths, band, expression, qa_band, qa_rule}` |
| `raster`, `vector`, `file` (`ext`), `folder` | a path; `rasters` a list of them |
| `field` | a field of the vector param `of` |
| `extent` | the keys `window`, `bbox` or `bbox_lonlat` (not the param's id) |
| `extent_lonlat` | `[lon_min, lat_min, lon_max, lat_max]` |
| `crs`, `date`, `month`, `formula` | text: `EPSG:n` or WKT, `YYYY-MM-DD`, `YYYY-MM`, the calculator's |
| `ints` | a list of whole numbers |
| `layers` | an object, a name to a series, as the formula calls them |

An output has `id`, `name` and `kind` (`raster`, `vector`, `table` a CSV, `model`,
`series`, `file`), and `dst` when the job may name its path in that key; the others
go to `output_dir`. One `output` event tells each output made (some are not: the
calculator writes a `result` image or a `series`). A series' `path` is its folder,
or a pattern (`dir/name_*.tif`) when the folder has other rasters, with `files`
(how many) and `first`. Before `done` comes `{"event":"result","value":{...}}`, the
operation's answer (as the MCP server's), its lists cut at 200 entries.

```json
{ "tool": "regularize", "series": "D:/data/s2", "step": "month", "fill": "linear",
  "output_dir": "D:/results/monthly" }
```

An answer may have `warnings`; each is told as a `warning` event before the
`result`, and is not in it. `train_classifier` warns of the samples left out for
having a value on fewer than `min_valid` % of the dates (and of the classes left
with none; the answer has `samples_given` and `samples_left_out`), and fails when
fewer than two classes keep samples. `classify` warns when no pixel, or under 1%
of the area's, was classified.

- `official_alerts`: DETER (Amazon or Cerrado, fetched from TerraBrasilis), a
  `vector` of dated polygons, or GLAD-L, GLAD-S2, RADD or integrated alert rasters
  (`files`, or read over the network when empty), on the grid of `like`, of `map`,
  or of `bbox_lonlat`. It writes `date` (the decimal year of each pixel's first
  alert, within `start` and `end`) and `confidence` (the class, 1 the lowest);
  `min_confidence` drops the lower ones of a raster product. With `map` (a map of
  change dates) it also writes the agreement map and the CSVs `summary`,
  `classes`, `alerts` and `lags`, as Validation > Alerts does.
- `delineate_fields`: as Tools > Classification & pattern recognition > Field
  delineation. A checkpoint not on the machine is downloaded only with
  `"download": true` (204 MB for the Trazo ones, 53 MB for FTW B3, CC-BY-4.0).
  It writes the `parcels` polygons (`dst`), the `class`, `interior`, `boundary`
  and `parcel_ids` maps, and `distance` for a temporal model.
- `tsa_chain` and `ard_chain`: the chains of Time series analysis and of
  Analysis-ready data. `steps` lists those to run (the windows' defaults when
  left out), a step's parameters are nested under its id
  (`{"fold": {"by": "month"}}`), and ARD takes `coarse` (ImproPhe) and `roles`
  (`{"roles": {"sza": 7}}`). Each step writes into `NN_step` under `output_dir`.
  The declared outputs `maps` and `series` stand for what the steps write: each
  event's `id` is `<step>.<output>` (`fold.mean`, `nbar.harmonized`), with
  `kind` `raster`, `series` or `file`; `hidden` marks what the windows keep from
  the layers. `script` is the chain in Python. A step the series cannot take is
  left out and told as a warning.

### Showing files in Janus

`jn open request.json` shows files in the window of Janus already open, as
layers, and brings it to the front; with no window, it starts one. This is how
another program hands files to Janus. The request is a JSON object:

```json
{ "paths": ["D:/results/yod.tif", "D:/data/plots.gpkg",
            ["D:/data/ndvi_2019.tif", "D:/data/ndvi_2020.tif", "D:/data/ndvi_2021.tif"]],
  "expression": "(b4 - b3) / (b4 + b3)" }
```

Each entry of `paths` is a layer: a file or folder, or a list of the files of
one series, a file a date. `expression` (the raster calculator's, or an index's
name) and `places` (pins, `{"col": ..., "row": ..., "class": ...}` in the active
layer's pixels) may be left out. A relative path of a file that exists is taken
from the current folder; `/vsi...`, `NETCDF:"..."`, URLs and wildcards are kept
as written. The answer is one line, `{"event":"done","in":"open"}` or
`{"event":"done","in":"new"}`, or `{"event":"error","message":"..."}` with the
exit code 1; it comes once the request is taken or the new window started, not
when the files are read. A request that no window takes in two minutes is
dropped. `JANUS_INBOX` names another folder for the requests (tests).

## MCP server

`janus mcp` (or `jn mcp`) makes Janus a server of the **Model Context Protocol**
on its standard input and output: an assistant (Claude Desktop, Claude Code,
any MCP client) works with your series through Janus's own engines, without
the window and without Python. Every result is a file (cloud-optimized
GeoTIFFs, VRTs, CSVs, `.janusmodel`), in the folder the call names or under
Janus's results folder (`results/mcp/<tool>_<time>`); its paths are in the
answer. Long calls report their progress and stop when the client cancels them.
`--threads N` caps the processing threads (default: Settings').

| Tool | What it does |
|------|--------------|
| `describe_series` | a series' size, CRS, pixel size, extent (also in longitude and latitude), bands, dates, what is shown |
| `list_indices` | the spectral indices by name, with their formulas |
| `pixel_series` | the values of places through time (pixels, coordinates or longitude and latitude; other bands too; `window` 3, 5 or 7: the mean of the pixels around each place) |
| `region_series` | each date's statistics of an area (valid share, mean, std, min, p10, median, p90, max); sampled when large |
| `check_expression` | a raster calculator text planned over named layers: the result (dates or an image), grid, layers read, or the error's line and column |
| `calculate` | the text computed: a COG per date (or VRTs computed when read) |
| `list_tools`, `describe_tool` | Zeit's tools, their parameters and outputs |
| `run_tool` | a Zeit tool on a series or an area of it (BFAST, CCDC, LandTrendr, trends, phenology...); TWDTW from samples or a vector (each class's mean series its pattern), the unmixing's endmembers from them, and `date` as [above](#command-line-without-a-window); the SOM's and k-means' clusters named by the samples' classes; the tools on maps (agreement of change maps) on `maps` |
| `tune_tool` | a change tool's parameters searched on reference points (a validation project's calibration split, or a vector file with a date field), as [Tuning on samples](#tuning-on-samples): the sets sorted with their scores, the Pareto front, the partial rank correlation of each parameter, the k-fold optimism of the best set; `tune.json` and `tune.py` (the same search in Python) in the folder |
| `regularize` | a fixed step (16 days, month, year): median, medoid or clearest date, gaps filled |
| `speckle` | a radar series through Quegan's multitemporal filter or Lee's |
| `harmonize` | Sentinel-2 taken to Landsat 8's OLI by HLS's bandpass adjustment (Landsat 7 and 4-5 by Roy et al. 2016 if asked); with `join`, a second series on the same grid joined in time |
| `warp` | a raster reprojected, resampled, clipped (gdalwarp) |
| `zonal` | each polygon's statistics, or areas of each class or change year, of maps; a CSV |
| `areas` | the area of each class or change year of maps (each pixel's own area); a CSV |
| `polygonize` | a map of classes or dates into polygons (a GeoPackage), small patches merged, simplified |
| `rasterize` | a vector layer on a raster's or a series' grid: 1 inside, each feature's number or an attribute |
| `train_classifier` | a Random Forest, TempCNN, L-TAE, Presto (a year's dates, fine-tuned) or U-TAE (patches of the area, on PASTIS's weights or none) on samples (places with a class, or a vector file and its class field), validated (by place for the forest) |
| `classify` | a `.janusmodel` applied to a series or an area: class map, probability, area of applicability |
| `stac_catalogs` | the STAC catalogues Janus knows (Earth Search, Planetary Computer, ...) and their collections |
| `stac_search` | a collection's items over an area and dates (and cloud cover): the dates found, the clouds of each, the bands to choose |
| `stac_series` | the search as a series: VRTs read in place, downloaded (a cloud-optimized GeoTIFF a date) or composited (best available pixel, greenest, medoid or median, the whole range or a year a period); masked by the quality band (cloud, shadow, cirrus and snow by default, `qa_mask` to choose) |
| `climate_data` | CHIRPS v3 rainfall (monthly, pentad or daily) for a box in longitude and latitude and a period, read from the Climate Hazards Center only over the box, one GeoTIFF a date in a folder that is a series (a file already there is kept: call again to retry the dates that failed); the answer carries the licence, the citation and the DOI |
| `describe_vector` | a vector file's layers: features, geometry, CRS, extent (also in longitude and latitude), fields, the first features |
| `vector_series` | each feature's series (a point's pixel, a polygon's mean) of a series; a CSV of feature, id, date, value and pixels |
| `open_in_janus` | files shown in Janus, places as pins: as layers of the window already open (it comes to the front; it watches an inbox beside Janus's data), else in a new window |

A series is a path (a folder, a file, a wildcard) or
`{"paths": [...], "band": 4, "expression": "NDVI", "qa_band": 7, "qa_mask": ["cloud", "shadow", "cirrus", "snow"]}`
(`qa_rule` names the rule; without it the rule comes from the band's name, QA_PIXEL, SCL or
Fmask, and the call asks for `qa_rule` when the name says nothing; `qa_mask` lists the
[classes masked](#the-quality-mask), by default all but water, and `[]` masks only the pixels
without data); a place is
`{"col", "row"}`, `{"x", "y"}` (the series' CRS) or `{"lon", "lat"}`; an area a
`window` in pixels, a `bbox` in the CRS or a `bbox_lonlat`.

Claude Code:

```
claude mcp add janus -- "C:\Program Files\Janus\janus.exe" mcp --threads 8
```

Claude Desktop (`claude_desktop_config.json`):

```json
{ "mcpServers": { "janus": { "command": "C:\\Program Files\\Janus\\janus.exe", "args": ["mcp", "--threads", "8"] } } }
```

## Using the window

| Action | How |
|---|---|
| Welcome and sample data | **Help → Welcome** (never shown by itself: Janus opens empty): *Open sample data...*, *Open folder...*, *Search STAC...*, the recent projects and the guides (*Which method?* is the site's list of methods, what each needs and gives). *Open sample data...* lists the small series of the guides (title, size, the guide) from a list kept with the releases of the repository (`JANUS_SAMPLES_URL` names another list, a URL or a path); *Download and open* fetches the files into the `samples` folder of Janus's data folder (`%LOCALAPPDATA%\Janus` on Windows) as a task of Tools → Tasks (progress, Cancel, in the line of downloads), checks each file's SHA-256 (a file that does not match is deleted) and opens it as File → Open does; a sample already downloaded says so and opens at once. Without a network the window says so and the samples already downloaded still open |
| Remote rasters (cloud) | **File → Open URL...** (`Ctrl+U`, a new layer): one URL per line, several make a series. `https://`, `s3://`, `gs://`, `az://`: cloud-optimized GeoTIFFs (AWS Earth Search, Planetary Computer with a signed URL, USGS, ESA...) are read in place through GDAL's network file systems: only the header, the overview level the map needs and the blocks looked at (the cursor's pixel, the detail tiles) are downloaded. Public S3 and GCS buckets need no account; private ones use the usual credentials (`AWS_ACCESS_KEY_ID`, `~/.aws`, `GOOGLE_APPLICATION_CREDENTIALS`, `AZURE_STORAGE_CONNECTION_STRING`...). Dates come from the file names, or from the folder each file sits in (Sentinel-2 COGs: `.../S2B_23KPQ_20230811_0_L2A/B04.tif`). The overview is cached on disk like any other |
| Build a series | **File → Build series...**: loose files (picked, or a folder's) grouped by the **date in their names** (as when opening); a date's files of one band **stacked as its bands** (their names from what tells the files apart: `S2_20210105_T1_B04` and `..._B08` give B04 and B08), its **tiles** (files of other extents) **mosaicked**; files of several bands each keep their bands. Every date on one grid (the files' extent at their finest pixel; one CRS: files of another are left out, reproject them first). The plan is shown before anything is written: the dates, each band's files and tiles, the files left out and why. Then a folder of **VRTs** (`gdalbuildvrt`'s own code: at once, nothing copied) or of **COGs**, `<name>_<YYYYMMDD>`, opened as a series (a task; its provenance kept) |
| Build a VRT | **File → Build VRT...** (also **Build VRT...** in the Files panel's menus): a folder of rasters, or some picked, joined into **one `.vrt` file**, opened on the map: a **mosaic** (one image: the same CRS, bands and data types; where files overlap the last of the list is on top) or a **stack** (a band per file, any size or pixel, the same CRS; with dates in the names it opens as a series). A box a file, **All** and **None**; the `.vrt` files of a folder start unticked (they may be mosaics of the same files); the files left out are listed with the reason. Nothing is copied, and the VRT uses relative paths, so a folder moved keeps working |
| Save a series | **File → Save series as...**: the active series, the quantity shown (a band, an index or an expression, its quality mask applied) or, for NetCDF and Zarr, every band (a variable each), over the whole layer, the visible area or the ROI, as a **multiband COG** (a band per date, its date in the band's name: it opens back as a series), a **NetCDF** (CF: time in days since 1970, x / y or lon / lat, the CRS as a grid mapping) or a **Zarr** with a time axis; opened back when saved (a task). Reprojected or clipped by polygons: Tools → Data preparation → Reproject, resample, clip first |
| STAC catalogs | **File → Search STAC catalog...**: Earth Search (Sentinel-2 Collection 1 L2A), Planetary Computer (Sentinel-2 L2A, Landsat Collection 2 L2, HLS S30 and L30, Sentinel-1 RTC), Brazil Data Cube (16-day cubes of Sentinel-2, Landsat and CBERS-4 WFI; Amazonia-1 WFI scenes `AMZ1-WFI-L4-SR-1` with `CMASK`; GLAD-grid Landsat bimonthly `landsat-tsirf-bimonthly-1` and yearly `landsat-tsirf-yearly-1` composites), Copernicus Data Space (CDSE: `sentinel-2-l2a` with `SCL_20m`, and `sentinel-1-global-mosaics`, a radar mosaic a month in VV and VH, 20 m) or another STAC API by its URL (*List all* gives its collections). The visible area, the ROI or a box in degrees, two dates and the maximum cloud cover; *Search* lists the dates found with their scenes and clouds (*Clearest* ticks those under 10%), then the bands (with their wavelengths; SCL, QA_PIXEL and Fmask as the quality band) and the cell size. Of the processings of a Sentinel-2 scene that a catalog keeps, only the latest is used. **Open as a layer** writes one VRT per date (the mosaic of the day's scenes, the clearest on top, on one grid: the CRS of most scenes, the finest band's cells; scenes of another UTM zone warped onto it) under `results/stac` and opens them, read in place; **Download as GeoTIFFs** writes the same series as cloud-optimized GeoTIFFs (Tools → Tasks). Planetary Computer's files are read with tokens Janus asks for and renews, also when the folder is opened again later. **Brazil Data Cube** supports an optional **BDC access key** (required by INPE from 2027-01-04, obtainable at `https://data.inpe.br/big/keyring`), entered in the STAC dialog (optionally persisted in `janus-rs.ini`) or via `BDC_ACCESS_KEY`. **Copernicus Data Space (CDSE)** search is public, while opening or downloading images from EODATA S3 uses free CDSE S3 keys configured in the STAC dialog (optionally persisted in `janus-rs.ini`) or via `CDSE_ACCESS_KEY_ID` and `CDSE_SECRET_ACCESS_KEY` (falling back to `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`); reopening CDSE VRTs later re-applies the cached or environment credentials. **Sentinel-1 RTC** (radar, VV and VH, 10 m; no clouds to filter, no quality band): the search lists the satellite's **passes** (ascending or descending, relative orbit) and keeps the one with the most scenes (*Pass*; mixing passes makes false steps), and the series opens in **dB** (the VVdB index, `10 * log10(VV)`; VHdB and VHVVdB, the ratio, and the radar indices of the library in the Display panel); Tools → Data preparation → Speckle filter smooths it. **Composite**: one image of the dates ticked (or *one a year*) instead of the series, written as cloud-optimized GeoTIFFs and opened as a layer (a task): the **best available pixel** (each pixel's clear observation of the highest score, every band from that date: its day of the year near a *target day* (`exp(-0.5 (days / ±)²)`, the middle of the dates unless typed as MM-DD), its distance to the nearest cloud or shadow of its date (0 at the first distance or nearer, 1 at the second or farther: 30 to 1500 m by default), its sensor (Landsat 7 after its scan line corrector failed in 2003: 0.5) and its scene's cloud cover, weighted 0.3, 0.5, 0.1 and 0.1; Griffiths et al. 2013, White et al. 2014; zeit's `build_annual_composites(method="bap")`), the **greenest** (the highest NDVI, Earth Engine's `qualityMosaic`), the **medoid** or the **median**. The best available pixel reads the quality band of every date first, in blocks of 1024 pixels with the margin of the cloud distance around them, chooses the winners, then reads the bands of the dates that win in each block only, each over the box of its winners there (and a pixel's next best date where a winner has a band without a value): most of a series is never downloaded (the job's log says how many pixels were read of those every date's bands would need); the greenest reads the red, NIR and quality bands of every date; the medoid and the median every band. *The date, score and clear observations of each pixel* adds a GeoTIFF per composite in its `info` folder (year, day of the year, score, clear dates). `--stac-composite bap|greenest|medoid|median[;yearly][;mask=cloud,shadow,snow|none]` with `--stac` (the composite's *Mask* checkboxes, the MCP `composite.mask`; default cloud, shadow, cirrus and snow, see [the quality mask](#the-quality-mask)). HLS's Fmask is a quality rule of its own (*HLS Fmask bits*), with the same classes. *Footprints as a vector layer*: the scenes' outlines with their id, date and cloud cover. See the [STAC guide](https://sacridini.github.io/janus/stac.html) |
| Climate data | **File → Climate data...**: the rainfall of **CHIRPS v3** (Climate Hazards Center, UC Santa Barbara; 0.05° or about 5 km, 60°S-60°N, from January 1981) for the map's visible area, the ROI or a box in degrees, between two months (the active series' dates, else the last ten years). *Monthly* (mm per month), *pentads* (six a month: days 1-5, 6-10, 11-15, 16-20, 21-25, 26 to the month's end) or *daily* (CHC's "rnl" files: the pentads' totals spread over the days by ERA5's timing, so not an independent daily product). The window says how many files and pixels before *Download*. Only the box is read from each remote cloud-optimized GeoTIFF (GDAL's `/vsicurl/`, not the whole 7200 x 2400 grid), as a task of Tools → Tasks (progress, Cancel, in the line of downloads; two files at a time, three tries each); one GeoTIFF a date, `chirps_2020-03.tif` (`chirps_2020-03-26.tif` for a pentad or a day), in a folder under `results/climate` named for the source, box and period (or the folder typed): a file already there is kept, so *Download* again reads only the dates that failed or are new. The folder opens as a series layer named *CHIRPS rainfall (mm/month)* on its coarse grid, on top, the series being studied staying active; the chart draws it as bars (put it on the right axis in the chart's *Series axes* menu; the calculator matches the grids by date). The files carry the source, the licence, the citation and the repository's DOI in their metadata, and `ATTRIBUTION.txt` and `climate.json` sit beside them. **Credit: CHIRPS is in the public domain (the Climate Hazards Center's copyright waiver; CC BY 4.0). Please cite Funk, C. et al., CHIRPS3, *Scientific Data* (2026), [doi:10.1038/s41597-026-07096-4](https://doi.org/10.1038/s41597-026-07096-4); data repository [doi:10.15780/G2JQ0P](https://doi.org/10.15780/G2JQ0P).** `JANUS_CHIRPS_URL` names another root (a mirror, or a folder with the same `monthly/global/cogs/...` layout). ERA5 is not offered: see the notes of phase 61 in IDEIAS.md |
| NetCDF, Zarr, HDF | open the file (or the `.zarr` folder): with several variables a list asks which one (name, shape, long name and units); the time axis is decoded from CF units (`days since 1970-01-01`, hours, months...) and calendars (`noleap`, `360_day`, `all_leap`...: a model's 30 February becomes the 28th/29th); hourly data are labelled with the hour. **Display** panel → *Variable*: another variable of the file, *level*: another value of the other dimensions (pressure level, depth, member); both reopen the layer in place. A lon/lat grid without a grid mapping is taken as WGS 84 |
| Pan / zoom | drag / mouse wheel (zooming out goes as far as the CRS's area of use and every layer, the basemap under all of it; zooming in until the finest layer in view, active or not, shows its pixels as large as the active one's may be, each drawn from its full-resolution tiles, not only its overview), `F` fits the active layer; trackpad: two fingers pan, pinch zooms |
| Pixel series | hover (exact once the mouse rests) |
| Command palette | `Ctrl+K` (or `Ctrl+Shift+P`; View → Command palette): type what you want (`bfast`, `evi`, `swipe`, `export png`, a layer's name): the menus' commands, every tool, the display modes, the spectral indices the active layer has the bands for (shown on it), the open layers (make active, zoom to), the panels, and the **features of the vector layers with labels** whose label holds what you type (any case; *Go to feature: ...*, up to 50: the map moves to it, picked in the attribute table); each with its category and keys, the ones used last first; arrows and `Enter`, or a click; one that cannot run now is faint, the reason on hover. `Esc` or a click outside closes it |
| Go to a coordinate | `Ctrl+G` (View → Go to coordinate...): latitude and longitude in decimal degrees (`-23.55, -46.63`; a decimal comma works when no point is used: `-23,55 -46,63`), or in degrees, minutes and seconds with or without the hemisphere (`23°33'S 46°38'W`, `23 33 S 46 38 W`, `O` for west too); UTM as zone + `N`/`S` (the hemisphere) or a latitude band (`23S 333000 7394000`, `23 K 333000 7394000`); `EPSG:code x y`; two numbers past the degrees' range are `x y` in the layer's CRS; `px column row` a pixel; **MGRS** too (`23K NQ 04514 96985`, with or without spaces: the cell's south-west corner), and a lone `N` or `S` after the zone is the hemisphere, any other letter a latitude band. The window shows where it lands (the pixel, or that it is off the layer); `Enter` or *Go* centres the map there (zoomed in to a screen point a pixel at least) with a mark that fades, and *Drop a pin there* adds a pin. `--goto PLACE` on the command line |
| Paste a geometry | `Ctrl+V` over the map (`Cmd+V` on macOS; also **Edit → Paste geometry...** and the command palette): WKT, GeoJSON or rows copied from QGIS, without making a file first. A small window says what it is and where it lands, then **Use as ROI**, **Add as layer**, **Drop pins** or **Use as transect** (see *Vector layers*) |
| Copy a coordinate | **Right click** the map where no pin is near (on a vector feature, *Copy coordinate* is at the end of its menu): the point clicked as *latitude, longitude* (decimal), degrees-minutes-seconds, **UTM** (`23S 504515 7496985`, the zone and the hemisphere), **MGRS** (`23K NQ 04514 96985`), the layer's (or the map's) CRS as `x y`, and the pixel (`column row`); a click copies it. UTM and MGRS are Janus' own (Krüger series, within nanometres of PROJ's) and are not offered beyond 84°N and 80°S (no UPS) |
| Measure distance and area | `U` (View → **Measure distance and area**): each click is a vertex (a drag still pans); the distance along the line is written beside each vertex and, from three vertices, the polygon they close is filled with its **area and perimeter**. A box over the map gives the last segment, the total, the area and the perimeter, with *Copy*. Geodesic on the WGS 84 ellipsoid (geographiclib) where the layer is georeferenced, in pixels where it is not; it works on the map in a vector layer's CRS and over vector layers alone. A double click or `Enter` ends the line (a new click starts another), `Backspace` takes the last vertex back, `Esc` leaves; `T` and `R` turn it off, and it turns them off |
| Saved views | View → **Saved views**: a name and *Save view* keep the view (its centre in longitude and latitude and its width in metres, so any layer in any CRS goes back to the same area; a layer without a CRS: its pixels), the date shown and the layers shown; a click on one goes back to it (the date by its label, the layers shown by their names when any is open), `x` deletes it. Kept in the settings; also in the palette (*Saved view: name*) |
| Minimap | `M` (View → Minimap): the active layer whole in the map's bottom right corner, the view as a rectangle on it; a click or a drag on it moves the map there. Drawn again only when what it shows changes. `--minimap` |
| Lens | `L` (View → Lens, or *Lens* on the swipe's bar): the swipe's comparison inside a circle that follows the cursor instead of right of a divider; `Ctrl` + wheel steps the date the lens shows (up: later; it takes its own date, as *Own date* on the bar) instead of zooming, the wheel alone zooms the map, `Alt` + wheel changes its size. `L` again turns it off (a swipe that was on before it, `C`, comes back as the divider). `--lens` |
| Status bar | at the foot of the window: under the cursor, the pixel (column, row), its coordinates in the layer's CRS and in longitude and latitude (WGS 84), and what the map shows there; at the right, the zoom, the map's scale on the screen (1:N at 96 points per inch) and the ground a screen pixel covers, the active layer's CRS, and the tasks under way (Zeit and deep-learning runs, downloads, exports) with the progress of the oldest: a click opens Tasks. The coordinates' format is *Settings → Interface → Coordinates* or a right click on them: *Auto* (as above), *Decimal*, *DMS*, *UTM* or *MGRS*, with *Copy* of the last point |
| Tools' windows | each tool is a window of its own, over the main one: move it anywhere, to another screen too; the rest of Janus stays usable while it is open. It opens centred on the main window, as do Janus' dialogs and notices, and keeps the size you gave it. The arrow at the left of its title bar (or a double click on it) **collapses** it to the title bar. **The title bar is the progress bar** of what the tool runs, collapsed or not: blue while it runs, grey while a download waits its turn, orange while it is cancelled, green when done, red when it failed (on a collapsed window until you open it); several tools running show each its own. The status bar's bar, at the bottom right, and the one on the map are those of **the last thing run**. The button that does the tool's work (Run, Download, Export...) is the coloured one. A window is as tall as its content, and its width can change only within limits (some dialogs have a single size); when the content is taller than the screen allows it scrolls, and Tasks, Exports, Properties and Map info can also be made shorter. The calculator, Class flows, Chips, Python history, Log and the shortcuts can be made as large as you like, down to a size where their controls still show |
| Downloads | every download runs in the background, the interface usable meanwhile: STAC series and composites, embeddings, the networks' weights (their megabytes said as they come). Each is a task in **Tools → Tasks** with its bar, its log and *Cancel*, and its bar on the map (top right); at most *Downloads at once* transfer at the same time (Settings, 2 by default), the others **wait in line** in the order they were asked for (*waiting* in Tasks, which says how many are before it; *Move first* makes one the next to start; the status bar counts those waiting). Two tasks needing the same weights or the AlphaEarth index download them once |
| Notices | a task that ends after a few seconds or more (or fails) leaves a notice at the bottom right: *Show in Tasks*, *Open folder*, *Log*; it goes after a few seconds (a failure stays longer) or with its **×**. A newer version's notice stands out (*New version*, the accent's border, **Update now**) and stays a minute. With Janus in the background, the system is asked for your attention (the taskbar's icon flashes; on a Mac, the Dock's bounces) |
| Compare pixels | click to drop a pin; with pins made, the pointer off the map leaves the chart to the pins (and the ROI) alone, without the last pixel it was on (with no pin that pixel stays) |
| Dates (bands) of a layer | `Tab` unfolds and folds the active series' dates (a stack's bands) in **Layers**; the up and down arrows move through the **Layers** list as it is drawn, as a click on the row above or below (a series becomes the active one, a vector layer or a map a run made is selected; group headers, web maps and the basemap are passed over, the list does not wrap round). With the active series unfolded they show the date (band) above or below on the map first, and go on to the row above or below the series past its first or last date |
| Close layers | the **Layers** panel: click a row to select it (a series also becomes active), `Ctrl` + click adds or takes a row, `Shift` + click selects the rows between; `Delete` or `Ctrl+D` (Mac: `Command+D`) closes the selected layers, series and vector layers alike (a row's menu: *Close the N selected*). The keys belong to the list until you click elsewhere |
| Remove a pin | right click it (Mac: Control + click, or a two-finger click on the trackpad), `Delete` (last one) or the **x** in the statistics table |
| ROI | `Shift` + drag: rectangular ROI, mean and p10–p90 per date (or a box plot per date: the *ROI* list above the chart); with *All visible layers* on the chart, also on every visible layer (its own pixels under the rectangle, reprojected if needed) |
| Polygonal ROI | `R` (or View → Draw ROI polygon), then click the vertices and close it on the first one, with a double click or `Enter` (`Backspace` undoes a vertex, `Esc` cancels); or, after `R`, drag a freehand outline (lasso), closed when you let go. The statistics, the local PCA of embeddings, the similarity to the ROI and the scatter use the pixels whose centres are inside; a Zeit run on the ROI covers its bounding box. **Alt + click** a polygon of a vector layer (holes included) to make it the ROI; View → Clear ROI |
| Edit ROI vertices | `Shift+R` (or View → Edit ROI vertices, the command palette) with an ROI, drawn or taken from a polygon of a vector layer (its file is not changed): a square at each vertex, a dot in the middle of each edge. Drag a vertex to move it; drag an edge's middle to add a vertex there; right click a vertex, or `Delete` / `Backspace` over it, to remove it (a ring keeps three). Each change is the ROI at once (its statistics read again) and a step of **Undo** (`Ctrl+Z`); `Shift+R`, `Esc` or `Enter` end the editing. A rectangle edited becomes a polygon of four vertices. Not a GIS editor: one ROI, its vertices only |
| Save ROI as vector | View → **Save ROI as vector...** (or the command palette): the ROI (a rectangle or a polygon, holes kept) as a GeoPackage (`.gpkg`), GeoJSON (`.geojson`) or shapefile (`.shp`, its text in UTF-8), by the name's extension, in the active layer's CRS (a GeoJSON in WGS 84 when the CRS has no EPSG code, as RFC 7946 asks), a feature with `name`, `layer` and `pixels`; *Open it as a vector layer* adds it to the map. **Alt + click** it later makes the same ROI again, the same pixels inside. A project (File → Save project) keeps the ROI too |
| Vector layers | File → Add vector layer..., the **Layers** panel (*Add vector layer...*), a drop or the command line: GeoJSON, Shapefile, GeoPackage (each of its layers), KML, FlatGeobuf, GML, GPX or a CSV of points; listed in the **Layers** panel with the series (a new one on top): show/hide, colour, style by a column, labels (a column's values on the map), move, remove; right click → Zoom to it, Attribute table, Extract series, Interpret. Hovering a point shows its attributes (lines and polygons: hold `Alt`); see [Vector layers](#vector-layers) |
| Series at points or polygons | a vector layer → **Extract series...**: the active layer or every visible one, a row per feature (a column per date) or a row per feature and date; CSV |
| Interpretation (labelling) | a vector layer → **Interpret...** (the **Interpretation** panel): `←` / `→` (or `N` / `Shift+N`, Page Down / Page Up) next / previous feature, `O` the next without a label, `1`–`9` its label, `0` clears it, `D` the date of the change (the date on the map), `Shift+D` none, `Q` / `W` / `E` the confidence, `Shift+E` another event, `[` / `]` the date on the map; with *Fraction cover* (Validation card): drag over the pixel's cells on an image to paint, right-drag or `X` erases; notes; *Export table...*; with *Response: one label per year* (Validation design or the panel's *Response*): a bar of years (default: the cube's years; or `2018-2023`, `2017, 2019, 2021-2024`, `2000-2020/5`), class and confidence per year, *n/a*, `Tab` / `Shift+Tab` the next / previous year, validated when every year has one; a row per point and year on export |
| Animation | File → Export animation (`Ctrl+Shift+A`): dates (from, to, step), frame rate, resolution, GIF / MP4 / WebM, date stamp, legend, scale bar, pins, ROI and vector layers; see [Animation](#animation-gif-mp4-webm) |
| Time | `←`/`→` previous/next date, `P` play/pause, click or drag on the chart; the time bar above the map (play, the date slider, the speed) shows with a series of two dates or more, not with a single image or vector layers alone. Under the slider, each date's **availability**: a bar as tall as the share of the visible area that is valid on that date (no cloud, no gap; of the overview), red under half; the pointer over it gives the share, a click goes to the date |
| Map mode, colormap, range | **Display** panel, for the active layer (range is automatic 2–98%, or typed, or dragged on the histogram) |
| Colormaps | a click on the colormap's strip (the **Display** panel, a graduated vector style, a map's settings, the embeddings) opens them all under their groups, with a filter by name: *Sequential* (Viridis, Plasma, Magma, Inferno, Cividis, Batlow, Lajolla, Bamako, Davos, Thermal, Haline, Algae, Ice, Matter, Rain...), *ColorBrewer sequential*, *Diverging* (RdBu, BrBG, PiYG, Spectral, RdYlGn, RdYlBu, PuOr, PRGn, Coolwarm, Vik, Roma, Cork, Balance), *Cyclic* (Twilight, RomaO, Phase), *Rainbow and terrain* (Jet, Turbo, Terrain, Oleron), *Qualitative* (Tab10, Tab20, Set2, Set3, Accent, Dark2, Okabe-Ito, Tol bright, Tol muted, Glasbey 32...) and Janus's own class colours. A diverging map of a run has its middle at 0 when its values cross it. **Palette** in a class legend (a categorical series, a vector layer coloured by category, a class map) recolours every class with a qualitative one, the colours again past its end; each colour can still be changed by hand. A class map of a run with more classes than its colours takes Paired (to 12), Tab20 (to 20) or Glasbey 32 |
| Stretch | **Display** panel → *Stretch*, beside *Auto*, per layer and kept in its style: *Percentiles* (2–98% by default, either end set), *Min-max*, or the *Mean ± kσ* (k set). The symmetric modes (anomaly, difference, trend) take it of the absolute values; a drop's magnitude and the seasonal peak start at 0; R² and the drop's date are unchanged. **Visible area** (also in the palette, *Stretch to visible area*) takes the stretch of the pixels in view and keeps it as a fixed range; *Auto* goes back. Only for the active series |
| Layer properties | **Properties...** in a layer's menu in the **Layers** panel (a series, a map a run made, a vector layer) or **Layers → Layer properties** in the palette: the *Summary* tab (the file, its driver and size on disk, the grid, the CRS with its code, units and area of use, the extent in the CRS and in longitude and latitude, the bands with type, no data, colour, scale and offset, overviews and blocks, the storage, the metadata and subdatasets; a vector layer's geometry, number of features and fields) and the `gdalinfo` / `ogrinfo` text with *Copy all*. Read by GDAL's own utilities on a thread, with no statistics; a map not saved shows its grid |
| Histogram | **Display** panel, under the range: the values shown (0.5–99.5% of them) filled in the colours the map gives them, dimmed outside the range, the colormap strip under it; drag a triangle (or its line) to move an end of the range, between them to move both, double click for the automatic range again; the pointer over it shows a bar's values and share. **Click a bar** to highlight its pixels on the map, the others dimmed to grey (click it again: none); **Shift + click** adds bars, **Shift + drag** a range of values; its share of the pixels under the histogram, *Clear* to end it. With *Largest drop: date*, a bar is a date: what dropped then. `--mode NAME,highlight=LO:HI` from the command line |
| Change between dates | **Display** panel → *Difference (value - reference)*: pick the *Reference* (a date, or *Previous date (t-1)*); diverging colours centered at 0, follows the time bar |
| Temporal composite | **Display** panel → *Temporal composite*: median, mean, maximum, minimum or number of observations of each pixel over a window: the shown date's year (the arrows and playback then go year by year), some days around the date (a moving window) or the whole series; with the season, only its dates. Computed in the map shader over the overview's dates each time the map is drawn (the median of up to 64 values: every k-th one beyond) |
| When it greens | **Display** panel → *Seasonal peak (when it greens)* (dated series, 6 dates or more round the year): each pixel's annual harmonic (`v = m + a cos θ + b sin θ`, θ the date's time of year) fitted by least squares to its dates with a value (in the season), as a colour: the **hue** the time of year it peaks (a wheel of the months on the map and in the panel, the cursor's peak marked), the **saturation** how much it rises and falls (the stretch: the peak-to-peak amplitude, 0 to its 98th percentile), the **brightness** its mean (*Brightness by the mean*, from a quarter; off: all bright). A September soybean and an April second crop in different hues, an evergreen forest or water grey; dates all in a few months give no fit (not drawn). The status bar gives the cursor's peak date, amplitude and mean; the PNG export a legend of the months. Computed in the map shader over the overview's dates |
| Season | **Display** panel → Season → *Only part of the year*: a window of days of the year (presets by months: DJF, JJA, Apr–Sep...; a start after the end wraps over the new year and belongs to the year it ends in). The dates outside it are left out of the temporal statistics (mean, trend, std...), the composites, playback and the arrow keys; the chart shades the season. Applies to every layer with dates |
| Largest drop | **Display** panel → *Largest drop: date* or *magnitude*: the largest decrease between consecutive valid observations (no-data dates skipped), dated at the lower one; the colour bar shows dates. Exact values for the cursor and pins in the **Statistics** panel |
| Classes (categorical data) | **Display** panel → *Categorical (classes)*: legend with colours, names and shares (click a colour to change it, untick a class to hide it); detection can be switched off or forced. **Classes over time...** (under the legend, and on the chart's toolbar) opens View → Analysis → Classes: *Shares* (each class's share at every date, its legend beside the chart: a click on a swatch hides or shows the class; one date, or a stack's band: a bar per class), *Transitions* (the matrix of two dates as a heatmap, the largest changes beside it) and *Flows* (Sankey). On the chart, a categorical layer's series has styles of its own: *Steps + markers* (the markers in the classes' colours), *Steps*, *Markers* or *Class blocks* (a block per date in its class's colour); every class is named on the Y axis. Values, trend and *Y = map range* do not apply to class codes and are disabled |
| Band, index, cloud mask | **Display** panel → Bands (one file per date with several bands): band A, optional normalized difference with B, quality band and the classes it masks (Cloud, Shadow, Cirrus, Snow, Water; [the quality mask](#the-quality-mask)); **Apply** reopens the layer in place |
| Spectral index, expression | **Display** panel → *Index or expression*: an index of the [Awesome Spectral Indices](https://github.com/awesome-spectral-indices/awesome-spectral-indices) (275, searched by name or domain; only those the series has the bands for: roles `N`, `R`, `RE1`, `S1`... placed by wavelength or band name, constants and wavelengths in place), or an expression typed over the bands (`2.5 * (N - R) / (N + 6*R - 7.5*B + 1)`, `nd(nir, swir1)`, `B08 > 0.3 = 1`); **Apply** reopens the layer showing it: map, charts, ROI, Zeit's tools, exports and Copy Python follow it. `--expr EVI` (or a text) opens the inputs so. *Open in calculator* takes it to the raster calculator |
| Raster calculator | **Tools → Raster calculator...**: an expression over the open layers, each by a short name in the *Layers* list (`s2.nir`, `dem`, `"any layer".band4`); bare band names are the active layer's. A series with an image uses the image at every date; two series are matched by date (the same day, the nearest within N days, the same month or year: a date without a match is no data); a layer on another grid is resampled, in another CRS reprojected (*Options*: whose dates, whose grid, the resampling, the quality masks). Operators `+ - * / % ^ < <= > >= == != and or not`, `name = expression` lines, rules `condition = value` (the result starts from the condition's first operand, or `result = ...`; `x == nan` tests no data), functions (`where`, `coalesce`, `clamp`, `nd`, `bit`, `qa`, math...), the date's `year`, `month`, `doy`... One argument of `max`, `min`, `mean`, `sum`, `median`, `std` (the population's, numpy's), `count`, `percentile` reduces a series over time to an image (no data skipped; `ndvi - mean(ndvi)` is each date's anomaly); `at(ndvi, 2003)` is one of its dates (a year, `200307` a month, `20030715` a day; the *Layers* list gives each date's), `at(ndvi, 2020) - at(ndvi, 1990)` two of them. Over time, in the series' real dates: `argmax(ndvi)`/`argmin` the date (decimal year) of the largest/smallest value, `first(ndvi < 0.3 and year >= 2020)`/`last(...)` of the first/last date a condition held, `longest(ndvi < 0.3)` the longest it held in days, `persist(ndvi < 0.3, 3)` 1 where the last 3 observations held; slices of the calendar `median(ndvi[2019-06 .. 2019-09])`, `mean(ndvi[11 .. 2])` (those months of every year); periods `max(ndvi) by year`, `mean(ndvi) by month` (a series of the years or months); windows `mean(ndvi, 90d)` (the dates of the 90 days up to each, `w` weeks, `y` years); lags `ndvi[-1]`, `lag(ndvi, 2)` (the pixel's previous observations with a value), `lag(ndvi, 1y)` (the nearest date a year before); `anomaly(ndvi, base=2015..2019, by=month)` (each date's z-score against its month in the base years; `by=doy, window=15d`). **Live** shows the result on the map as it is typed (the overview's size, a layer marked preview; a reduction drawn as its dates are read, "max so far: 23 of 107 dates"; a series at the date shown); **Chart** gives its values at the cursor or the first pin under the editor (the result's series, or an image's value with the values its reductions reduce; a part of the text selected drawn too). A reduction read by several dates (`ndvi - mean(ndvi)`, an anomaly's climatology, `(s - min(s)) / (max(s) - min(s))`) is computed once, on every thread, into an image beside the result, by a virtual layer too (each date computed it again); a result's overview reads only the rows it shows, as a series' own does, also through a lag's or a window's VRTs (41 dates of 7318 × 7329, 8 threads: `s - mean(s)` 7 s + 5 s, `s * 2` 2 s, `mean(s, 3y)` 6 s, `s - s[-1]` 23 s). Janus reads the result's VRTs itself: their files straight, each file's block by one thread, on the processing threads (eight at most), the values GDAL's VRT gives bit for bit (GDAL reads what it does not cover: a file on the network, another kind of VRT); on the guide's 107 dates of Sentinel-2, 3 threads, `count(nd(N, R) > 0.5)` is on the map in 0.8 s (2.6 s through GDAL's VRT), a pin's 107 values in 0.1 s (1.1 s), its median written as a COG in 1.1 s (3.7 s). A band of one file with overviews, zoomed out, shows the expression (GDAL's VRT showed the file's overview: `x * 2` as `x`). While a result's dates are computed, a bar on the map and one in the calculator say so (`Computing "calc": 12 of 41 dates`). The editor colours the text, completes names (`Tab`/`Enter`, `Ctrl+Space`), explains the name under the pointer and underlines an error as it is typed; `Ctrl+Enter` or **Run** adds the result as a layer: VRTs computed as the map reads them, or cloud-optimized GeoTIFFs (a task). History and favourites kept; *Examples*; the index library inserts formulas. `--calc TEXT [--calc-run]` |
| Regularize series | **Tools → Data preparation → Regularize series...**: the active series at a fixed step (8 or 16 days, monthly, yearly, any number of days; periods from the first date's day, month or year, as pandas' resample, the empty ones too): each period's **median** (each band's), **medoid** (the observation nearest the bands' medians, so its bands come from one date; zeit.regularize_time_series) or **clearest date** (the value of the period's date with the most clear pixels that has one); the band, index or expression shown with its quality mask, or every band (masked). Empty periods left empty, or filled **linearly** in time or from a **Whittaker** curve (λ; the values kept, the ends not extended) when the values around are at most N days apart. On the whole layer or the ROI, in blocks of rows on the processing threads; a COG per regular date (`<name>_<YYYYMMDD>.tif`) in a folder that opens as a new series when done (a task in Tools → Tasks; its provenance kept) |
| Radar in decibels | a series with a file per date whose bands are named VV, VH, HH or HV, in **linear** backscatter (float), opens in **dB** (`10 * log10(VV)`: *VVdB*, else VH, HH, HV; a sample of the values tells); the few pixels below zero that the removal of the noise leaves on water have no value then; bands **already in dB** are shown as they are; integer files (uncalibrated digital numbers) and a band chosen by hand are left alone. *Clear* under *Index or expression*, then *Apply*, goes back to the band. On a series in dB (the VVdB and VHdB indices, any `10 * log10(...)` of a power, bands in dB) every **mean shown as a level** is taken on the linear power and converted back: the ROI's, the Statistics panel's, the temporal mean and mean composite, the year x day heatmap, the zonal statistics and the MCP's. (The mean of the decibels themselves comes out low, by about 0.5 dB for Sentinel-1's speckle.) Anomalies, standard deviations, z-scores and trends stay in dB around the mean of the decibels, and so does a ratio in dB (VHVVdB), where the two bands' biases cancel |
| Radar's speckle, zoomed out | the overview and the map's intermediate detail of a radar series in dB are the **mean** of the pixels each one covers (on the linear power), rather than one of them: the zoomed-out map says *overview 1:4.0, mean*. The maps over time made from the overview (mean, trend...) gain as much; zoomed in to the full resolution the pixels are the file's. Files with GDAL overviews are averaged from up to 4 x 4 samples of them; remote files and a single file of every date interleaved by pixel are sampled as any other series |
| Radar's passes | a series from the STAC search with *all passes* keeps each date's pass (*descending 83*), and one of ESA's original Sentinel-1A or 1B products the relative orbit their names tell. The chart and *Analysis → Radar* then draw **one line per pass** (a checkbox of the chart's options), each with its line style and markers in the series' colour: passes see the ground from different sides and angles, and one line through all of them zigzags. The trend and the statistics are of every date; Copy CSV has a *pass* column. Two passes on one day are two dates, and the series' dates then have their time (*2023-01-02 09:50*; in the files' names *2023-01-02T0950*); an older series' folder keeps the mosaic it was made with: search again. The speckle filter keeps each date's pass, and the project the checkbox |
| Speckle filter | **Tools → Data preparation → Speckle filter...**: a radar series (Sentinel-1's VV and VH) through **Quegan's multitemporal filter** (each date's window mean times the mean, over the dates with a value, of each date's value over its own window mean; Quegan & Yu 2001: the speckle averaged through time, each date's changes kept) or **Lee's** (each date alone: the window's mean plus the pixel's departure from it, weighted by how much more the window varies than the speckle of L looks does; Lee 1980; Sentinel-1 IW GRDH 4.4 looks); a window of 3 to 15 pixels, cut by the series' edges, counting the pixels with a value only. Every band of every date on the linear values (not dB), the whole layer or the ROI, in blocks of rows on the processing threads; a COG per date in a folder that opens as a new series shown as the one filtered (its dB) |
| Harmonize sensors | **Tools → Data preparation → Harmonize sensors...** (zeit's `bandpass_adjust`): a series that mixes Landsat and Sentinel-2 has a step wherever the sensor changes, which CCDC or BFAST read as a break. The Sentinel-2 dates go through the **bandpass adjustment of HLS** (Claverie et al. 2018; HLS v2.0 User Guide, table 5): a line per band and unit (2A, 2B, 2C; unknown taken as 2A), `OLI = slope × MSI + intercept`, for the coastal, blue, green, red, narrow NIR (B8A) and SWIR bands; Landsat 8 and 9 stay as they are (OLI is the reference, as in HLS). Landsat 7 and 4-5 stay as they are too unless asked: then Roy et al. 2016's lines (reduced major axis or least squares), fitted on pre-collection data. Each date's sensor comes from its scene (the STAC item a search's VRT records, else the file's name: `S2B_MSIL2A_...`, `LC08_L2SP_...`) or is chosen for all; HLS products are refused (already adjusted). Sentinel-2's broad NIR (B08) has no line and is left as it is (search with B8A to adjust it). The values are reflectance or reflectance × 10000, as found (the intercepts scaled). **Join with** another open series on the same grid (a Sentinel-2 search and a Landsat one, the second reprojected onto the first's grid): both adjusted, their dates in one series, the bands they share named by role (Blue, Green, Red, NIR (narrow), SWIR 1, SWIR 2), in the units of the first, each masked by its own quality band. Only HLS's bandpass step, not its atmospheric correction or BRDF normalization. The whole layer or the ROI; a COG per date in a folder that opens as a new series; `--window harmonize[-run]` |
| Polygonize | **Polygonize...** in the menu of a run's map or of a series (its date shown, **the quantity shown**: its band, index or expression with the quality mask, named in the window) in the Layers panel: the map's patches (pixels of one value, 4 or 8 neighbours) as polygons in a GeoPackage that opens as a vector layer, each with its `value`, `class` (the class names), `date` (a map of years), `area_ha` and `perimeter_m` (geodesic, on the CRS's ellipsoid), `pixels` and the mean of another map of the same grid (`mean_<map>`, a loss's magnitude). A **minimum area** first merges the smaller patches into the neighbour they share the longest border with (the minimum mapping unit of Post-process), a patch with none is left out; the outlines can be **simplified** (a tolerance in metres, their topology kept). A task in Tools → Tasks; its provenance kept |
| Rasterize | **Rasterize on the series' grid...** in a vector layer's menu: its features burned on the active series' grid (its CRS, origin, pixel size and size; the features reprojected to it) through GDAL's own rasterizer (the same pixels as `gdal_rasterize`): **1 inside, 0 outside** (a mask), **the feature's number** (1, 2... in reading order) or **an attribute** (a number as it is; a text as **classes**, numbered by name, their names and colours on the layer); the pixels whose **centre** is inside or **every pixel touched**; a later feature over an earlier one. A task whose GeoTIFF opens as a layer, ready as a Zeit tool's mask (*Only where ... is not 0*, under its scope); its provenance kept |
| Zonal statistics over time | **Zonal statistics over time...** in a vector layer's menu: each feature is a zone (its pixels those whose centre is inside, or every pixel touched; a pixel in several features counts in each), through every date of the active series (**the quantity shown**, named in the window: its band, index or expression, with its scale and quality mask) or a run's map, on every feature or within the ROI: for **values** each date's count, mean, standard deviation, least, percentiles 10, 25, 50, 75, 90 and largest; for **classes** each class's pixels and area (each pixel's true area, as in Areas) at every date and the **transitions** between two dates; for a **map of change dates** the area by year. The zones named by an attribute or their FID. A task writing `zonal_long.csv` (a row per feature and date, and class), `zonal_wide.csv` (a row per feature, a column per date: the statistic chosen, or each class's ha), `transitions.csv`, and a GeoPackage of the features with those columns added, opened as a layer; Analysis → Zonal draws a feature's series; its provenance kept |
| Reproject, resample, clip | **Tools → Data preparation → Reproject, resample, clip...**: the active series' files (or a run's map) through gdalwarp's own code (the same result as the `gdalwarp` command, whose arguments the window and the task's log show): to **a CRS** (EPSG:4326, ESRI:102033, a PROJ string, a WKT), **the CRS of a layer** or **the grid of a layer** (its CRS, origin, pixel size and extent: the maps aligned pixel to pixel), a pixel size (optionally aligned, `-tap`), resampling near, bilinear, cubic, average, **mode** (the default for classes), min, max or med; the whole layer, the visible area, the ROI or **the polygons of a vector layer** (the pixels outside them without a value, cropped to them); no data, data type; **COG**, GeoTIFF or **virtual** (warped VRTs: nothing written, ready at once). File by file on the processing threads, into a folder that opens as a new series (a task; its provenance kept) |
| RGB of three bands | **Display** panel → RGB composite (one file per date with several bands): *Three bands of each date as RGB*, a preset (true colour, colour infrared, SWIR, agriculture, land/water: bands found by their names or wavelengths) or any three bands, the map's date or a fixed one, the stretch of each channel (2–98% of the first image, kept for every date; *Stretch to this image*). The chart, the cursor and the tools keep the series' band or index; zoomed in, the visible area is read again at full resolution; map panels, the swipe, PNGs and animations show it too. A **radar** series with two polarizations offers *VV, VH, VV/VH as RGB (dB)* (or HH and HV), the same picture from linear values and from decibels. Kept in the project |
| Python of a series | Time series panel → **Python...** → a pin or the ROI: a short script (only `pip install zeit-cdts`) that reads the same series with Zeit's `zeit.load_raster` (the dates, the bands and a window around the pin or the ROI, read lazily: a few lines of xarray for the normalized difference, the quality band's rule and the scale and offset) and, with a Zeit tool on the chart, makes the same Zeit calls with the same parameters (the pin's or the ROI's mean series; CCDC, S-CCD, NDFI, CODED and Tmask get the bands by role and the Fmask codes); shown in the Python history's editor, to read, change, copy or save |
| Python history | **Tools → Python history...** (or the palette): every finished run as Python, kept between sessions (`history.jsonl` in Janus' settings folder, the last 5000). See [Python history](#python-history) |
| Reset layout | **View → Reset layout** (`Ctrl+Shift+R`, Mac: `Command+Shift+R`): every panel docked where it was at the first start, the floating windows (Exports, Tasks, Log, Settings) back to their first size and place, map panels to the right of the main map; the panels open stay open |
| Performance panel | **View → Performance** (hidden by default, and not kept open from one session to the next): timings, threads in use, Zeit status, overview memory, full-resolution cache (progress, size, read times, **Build it now**), disk cache (what the caches take, their budget, the disk's free space) |
| Settings | **File → Settings...** (`Ctrl+,`, Mac: `Command+,`): the interface (Modern or Classic) and its theme, font size, whether the Files panel follows what is opened, processing threads, overview memory, the disk cache budget (automatic or set by hand), full-resolution cache (when it is built) and clearing the caches; kept between sessions (see [Settings](#settings)) |
| Several series | **Layers** panel (*+ Add*) or File → Open (`Ctrl+O`): each opens as a new layer; several images that are not dates of one series: *File → Open files as separate layers...* or a drop with `Shift`. The panel is a table of contents: the active layer's opacity on top, then one list, top of the list drawn on top, the basemap its last row (under every layer); *Add embeddings* folds under it: series, the maps of the runs and vector layers in one order, as in a GIS (a new series or map goes over the other rasters but under the vector layers, a new vector layer on top; a vector layer can then be moved under a raster one, or a raster over it); a row a layer (the eye shows or hides it, a picture of it in its colormap or geometry, its name over its dates or kind, the date shown at its right, a **⋯** menu while the pointer is over it); click a series to make it active (`Space` shows or hides it), double click to zoom to it, drag any row onto another to reorder. **Right click** (or **...**): make active, zoom to it, opacity, move (to the top, up, down, to the bottom), **Export** (map as PNG, values or rendered view as GeoTIFF, animation), close; a vector layer's: colour, attribute table, interpret, extract series, zoom to it, **Export as** GeoPackage, GeoJSON, Shapefile or CSV, remove. The arrow unfolds a series: its dates (a stack's bands, unfolded from the start) a row each, the one shown with its eye open (a click or its eye shows another; its menu exports that date alone or opens it as a layer of its own). The maps a run makes (LandTrendr's year of detection, magnitude...) are layers of their own, not rows of the series: each its eye, its place in the order, its group; hiding or closing the series leaves them on the map. A map's arrow unfolds its colormap and range, or its classes' legend; a click selects it (the **Display** panel then shows its colours, and Pixel values its histogram); its menu: opacity, *Show only this map*, move, group, **Save as GeoTIFF**, save every output of its run, remove (Delete removes the ones selected; the files stay on disk). With five or more, a filter by name keeps the list short |
| Recent files | **File → Open recent** lists the last ten things opened (a series' files, a folder, URLs, a NetCDF variable, vector files; not projects, which have *Recent projects*), newest first, by the file's or folder's name (*and N more* for several files; the hover shows the paths): a click opens it as a new layer again. A file that is gone is greyed with *Not found*; *Clear recent* empties the list. The palette has *Open recent: ...* and *Clear recent files* |
| Blend, styles, groups | **Layers** panel: the active layer's **blend mode** beside its opacity (Normal, Multiply darkens by the layers under it, Screen lightens, Add sums, Darken and Lighten keep the darker or lighter of each channel), also under *Blend* in a series' menu (`--blend MODE` on the command line). A row's menu → **Style**: *Copy style* (its mode, each mode's colormap and the ranges set by hand, the stretch per date, the RGB bands, opacity, blend, its classes' names, colours and visibility; a vector layer's colour), *Paste style* on the layers selected (or the row), the **saved styles** (kept in the settings, given with a click, `x` deletes one) and *Save style* under a name. **Groups**: select rows (`Ctrl`/`Shift` + click) → *Group the N selected*: they go next to each other in the drawing order under a row of their own, whose eye shows or hides them all, whose arrow folds them, whose click selects them (`Delete` closes them) and whose menu renames it, moves it to the top or the bottom, ungroups it or closes its layers; a row dropped on a member (or on the group's row) joins it, *Out of its group* takes one out. The palette has *Blend: ...*, *Copy style of the active layer*, *Paste style on the selected layers* and *Group the selected layers* |
| Basemap | **Layers** panel → Basemap (the list's last row): its eye shows or hides it; click the row (or its arrow) to pick a source (None = nothing downloaded); opacity in its **⋯** menu; `S` shows or hides satellite imagery (Esri World Imagery, or the imagery source picked); *Custom XYZ URL*: the URL (`{z}`, `{x}`, `{y}`; `{-y}` for TMS rows; applied when you leave the field), the attribution to show, the finest zoom and the tile size. The source and its settings are kept between sessions, but it starts hidden, as does every series opened (its eye shows it); the map panels' and the swipe's layer list has *Basemap only* |
| Web layers | **File → Add web layer...** (also *+ Add* in the Layers panel and the palette): a server's URL or a preset (TerraBrasilis' DETER and PRODES, IBGE, an OGC API demo); the service found from the URL (OGC API - Features, WFS, WMS tried in turn) or chosen (WMS, WMTS, WFS, OGC API - Features); *Connect* lists its layers (title, name, the abstract on hover; a filter by name, title or abstract). **A map** (WMS, WMTS): *Add map layer* puts it on top of the drawing order, drawn as the basemap (Web Mercator tiles around the view, a GetMap per tile through GDAL's WMS driver; WMTS by a Google-compatible tile matrix set, its image formats only: vector tiles are not drawn; a dimension such as Time at the server's default), with its style, format, *Transparent*, opacity and, for a layer with a time dimension, the server's default, a time typed, *the series' date* (the last time listed not after the date shown) or *up to the series' date* (from the first time to it); its credit on the map and in the exports; its row's menu: opacity, time, reload its tiles, move, remove; **Map info**: a click on the map asks the visible WMS maps whose layer is queryable what is there (GetFeatureInfo at their time, in GeoJSON, plain text or HTML, whichever the server offers first in that order; the tolerance in pixels as drawn), the window listing each map's features and fields. **Features** (WFS, OGC API): the visible area, the ROI, the active layer or the whole layer (the box sent to the server), *At most* (50000 by default), a date field with two dates and an attribute filter (OGR SQL; both sent to the server when it takes them); *Fetch features* is a task of Tools → Tasks (progress, Cancel): paged into a GeoPackage in the cache's `web` folder (the same request within 12 h read from it; files older than 7 days removed), opened as a vector layer named after the server's layer (*(first N)* and a notice when the cap was reached); every vector tool works on it, *Export as...* keeps it. A WFS's fields and features are read with the capabilities the window already has (GDAL's driver does not ask for them again: 1.4 s instead of 3.7 s on IBGE). Errors (no connection, the server's error, a bad URL) are said in the window; nothing waits on the interface. Projects keep the maps and the fetched layers' requests (fetched again when the GeoPackage is gone). `--web-layer URL,LAYER[,SERVICE][,KEY=VALUE...]` adds one once the series is open (keys `time=DATE|series|upto`, `field=`, `from=`, `to=`, `max=`, `opacity=`, `area=0..3`, `dialog=1`, `filter=`). Compared with geopandas, OWSLib and requests: `tools/bench_ogc_vs_python.py`, `bench/ogc-vs-python.json` |
| Official alerts | **Validation & uncertainty → Official alerts...** (the Validation panel's *Alerts* tab): a run's map of change dates (LandTrendr, CCDC, BFAST, CODED...) against official alerts (or a map of dates from disk: a layer or a file, in decimal years, YYYYDDD, YYYYMMDD or days since 1970, detected), on the map's grid, over the area both cover and a window of dates: **DETER** (INPE; TerraBrasilis' WFS, Amazon or Cerrado, fetched for the map's area in a task and opened as a vector layer), any **vector layer** of dated polygons (a date field, a class field), or **alert rasters**: UMD's **GLAD-L** and **GLAD-S2** (read from UMD's public GeoTIFFs for the map's area, no key, or from files), Wageningen's **RADD** and GFW's **integrated alerts** (their GeoTIFFs need a GFW API key: open them from disk, or *Of the map's area* reads GFW's public map tiles, zoom 14, and decodes their colours). **Compare** (a task of Tools → Tasks) gives the area of change in both, only in the map, only in the alerts; the alerts the map detects (by area, by count, by their own area) and the map's change the alerts confirm (by area, by patches), Dice; the lag (the map's date minus the alert's: median, quantiles, the share within 30, 90 and 365 days, a histogram); by class (DETER's classname) or confidence; the **agreement map** (both, only the map, only the alerts) and, for rasters, the alerts' dates join the layers; *Export CSV...* writes the summary, the classes, every alert, the lags and the agreement map. See [Official alerts](#official-alerts-against-a-map-of-change). `--alerts SOURCE[,KEY=VALUE...]` compares once a map of change is there (`mapfile=PATH`, `dates=auto|decimal|yearday|ymd|days` for a map from disk) |
| Browse files | **Files** panel: double click opens, right click → Add as layer or Add to favorites; Ctrl+click selects several files; hover a folder for what it would open as. Opening a series expands the tree down to it (Settings → *Files panel follows what is opened*) |
| Add by dropping | drop files or a folder on the window: a new layer (several files make one series of their dates; with `Shift` held, each file a layer of its own) |
| Seasonal views, classes over time, scatter | **View → Analysis** (see above) |
| Chart of several layers | Time series panel → *All visible layers* (one marker shape per layer) |
| A second Y axis | with *All visible layers* and two or more layers open, the chart's **Series axes** menu lists each layer: **Right axis** draws its series (cursor, pins, ROI) against a second Y axis on the right, with its own range, fitted to the left so that both share the same marks (a rainfall of 0-300 mm beside an NDVI of 0-1); *Right axis = map range* locks it to the layer's colour range; **Bars** draws the layer's series as bars from 0 in its colour, a month wide at most 0.8 of the median step (rainfall totals). The legend says *(right)* after the series on the right axis; the inspector and the tooltips show the real values, not the plotted ones. When two layers' ranges differ by more than 10 times, *Right axis*'s hover text says so (nothing is changed by itself). The stripes keep following the cursor's series of the active layer. **Save figure...** draws the right axis too. A layer on the right needs another on the left |
| Shift by the lag | when a layer is the result of a calculator `corr(x, y, lag=k)` (its run's provenance has the program), the *Series axes* menu offers *Shift y by the lag (k)*: y's series is drawn k later (days, weeks, calendar months or years of the lag, or k observations), labelled *(shifted +k)*, so that its peaks fall under the peaks of x they were correlated with. Off by default; a view only (the data and the inspector's dates are not changed) |
| Second monitor | drag a panel's tab out of the main window |
| Maps side by side | View → New map view (`Ctrl+T`): pick the layer and, if wanted, its own date and mode in the panel's bar; every panel follows the same pan/zoom; close it with its tab's **x** or `Ctrl+W` (the focused panel, else the last one opened) |
| Swipe | View → Swipe (`C`): drag the divider (white line with a handle); the bar above the map picks what is right of it: a layer and, if wanted, its own date and mode, or *Basemap only*; **Swipe off** or `C` again closes it |
| Space-time transect | `Ctrl` + drag a line on the map (Mac: `Command` + drag), or `T` / View → Draw transect, then drag; a **polyline** (a river, a road, a valley): `T`, then click its vertices, a double click or `Enter` ends it (`Backspace` undoes a vertex); **Alt + click** a line of a vector layer: the transect along it; `Esc` cancels. **Transect** panel: distance from A along the line (X; dashed verticals at the bends; no data where a polyline leaves the layer) × dates (Y, oldest on top); hover a cell = distance, date, value, marked on the map; click = go to that date; Values / Anomaly (− each place's mean); Copy CSV (a row per date, a column per sample); Clear, or close the panel |
| Profiles of every line | **Profiles of every line...** in a line layer's menu (Layers panel): every line (each part of a multi-line) sampled about a pixel apart along its length, as the transect samples it, through every date of the active series or those from one to another; the values the chart shows. A task (Tools → Tasks: progress, cancel; the processing threads) writing `profiles.csv`, a row per sample and date (`fid`, the fields chosen, `part`, `sample`, `distance_m` (metres; `distance_map_units` in a CRS without an EPSG code), `x`, `y`, `col`, `row`, `date`, `value`; samples off the series left out), and optionally `profiles_wide.csv` (a row per sample, a column per date) and the samples as **points**, `profiles_points.gpkg` or `profiles_points.shp` (the wide table's rows in the series' CRS: `fid_line`, the fields, `part`, `sample`, the distance, `col`, `row` and a column per date; a shapefile's names cut to 10 characters, at most 255 columns); its provenance kept |
| Chart options | style (lines ... bars; a categorical layer: steps, markers, class blocks), values/anomaly/z-score/seasonal anomaly/CUSUM, trend (OLS/Sen), Y = map range, stripes, the ROI's spread (p10–p90, box plot, fan, density), per layer: right axis, bars, shift by a lag (*Series axes*) |
| Map as a figure | File → Export map as PNG... (`Ctrl+E`): resolution (1×, 2×, 4×), background, date label, legend, scale bar, coordinate grid (longitude and latitude, or the layer's CRS), north arrow, title, pins, ROI and vector layers; *Save to*: the file (a path, a name alone for the last export folder, or **Browse...**), then **Export** (or `Enter`) |
| Data for QGIS | File → Export values as GeoTIFF... (`Ctrl+Shift+E`; the active layer at the date: visible area or whole image) or Export rendered view as GeoTIFF... (`Ctrl+Shift+V`; RGBA as shown, georeferenced) |
| Projects | **File → New project / Open project... / Save project** (`Ctrl+S`) **/ Save project as... / Recent projects**: a `.janus` file (JSON) keeps the series (their files, band, index or expression, quality mask, date, style, opacity, blend, visibility), the vector layers (colour, visibility), the runs' maps (their GeoTIFFs, colours, range), the drawing order, the groups, the active layer, the pins, the ROI (box or polygon), the transect, the view, the swipe, the map panels, the basemap, the web layers (the maps, and the fetched layers' requests), the saved views and the season. Paths are kept relative to the project's file (and absolute, used when the relative one is not found), so a folder with the project and its data can be moved or shared; a file not found leaves its layer out with a notice, the rest opens. The window's title gives the project's name, `*` when it has changes not saved; New and Open ask what to do with them (Save, Discard, Cancel); closing Janus does not ask, the session (changes included) is kept. Opening a `.janus` file (File → Open, a drop on the window or `jn work.janus`) opens the project. The session is kept every minute and at exit (`last-session.janus` beside Janus' other data) and, with *Settings → Reopen the last session at start* turned on (off by default), reopened at the next start |
| Undo | `Ctrl+Z` undoes the last change to the layers, `Ctrl+Shift+Z` or `Ctrl+Y` redoes it; **Edit → Undo / Redo** says what (*Undo Opacity of NDVI*, *Undo Close Landsat*). Undone: closing layers (a series, a vector layer, a run's map: opened again in their place, with their style and date), opening them, styles, opacity and blend, colours, the drawing order, groups, visibility, names, pins, the ROI and the transect. A slider or a layer dragged is one step, whatever the frames in between; panning and zooming, the date shown, the panels and the active layer are not steps. The last 100 steps are kept; opening a project or New project starts again. A text field keeps its own `Ctrl+Z` |
| Save a tool result | right click it in the **Layers** panel → Save as GeoTIFF..., or File → Export Zeit result as GeoTIFF. A copy of the result: Float32, full resolution, the series' grid and CRS, no data = NaN, named `<layer>_<tool>_<output>.tif` |
| Save every output of a run | right click a result → Save all outputs of this run... (`Ctrl+Shift+S` for the run of the result on top): all of them (e.g. LandTrendr's year of detection, magnitude, duration, rate, DSNR, values before and after) into a folder at once; the popup lists the files and warns before replacing one |
| Save embeddings | File → Export embeddings as GeoTIFF... (`Ctrl+Shift+M`; when a layer is drawn as embeddings): the view shown, visible area or whole layer, at full resolution; see [Embeddings](#embeddings) |
| Export progress | File → Exports (`Ctrl+J`; opens by itself with each export): progress, cancel, open the folder |
| Shortcuts on a Mac | `Command` instead of `Ctrl` (e.g. `Command+E`, `Command+Shift+S`) |
| Series as text | **Copy CSV** in the Time series and Transect panels |
| Charts as figures | **Save figure...** in the Time series and Transect panels and in Analysis' plots: PNG or SVG exactly as on screen (the interface's own look, 1x to 4x), or for a paper (size in mm, dpi, font in pt, light colours); see [Figures](#figures) |
| Zeit tools | The **?** at the top right of each tool's window (the Zeit tools, the raster calculator, Time series analysis, Analysis-ready data, Classification, Field delineation, STAC, the validation panel and its Alerts tab, and the data preparation and vector windows) opens that tool's guide on the site in the browser (the method's page, or its place in the list of methods). Hover a parameter for its help and its default. **Tools** menu, grouped by the question asked in the order of a workflow (*Data preparation*: Tmask, Smoothing, Interpolate, Standardize, clear-sky observations, ImproPhe, Regularize, Speckle filter, Harmonize sensors, Reproject; *Spectral analysis*: NDFI, spectral unmixing; *Temporal dynamics*: phenology, Mann-Kendall, AR(1) trend, temporal metrics, fold by period, linear trend of a fold, polar phenology; *Change detection*: CAT (change, aftereffect, trend) and the others; *Spatial pattern analysis*: emerging hot spots, SNIC, texture; *Classification & pattern recognition*: TWDTW, SOM, k-means, post-processing, the Classification window, field delineation; then the raster calculator and Tasks) → tool window (parameters, chart fitting, raster runs); progress in **Tools → Tasks** |
| Zeit logs | **Tools → Log** (or **Log** next to a task): the log of each raster run, followed live (what ran, its progress, outputs, the end or the error); Copy, open the file or its folder |
| Tool results | layers of their own in the **Layers** panel (over the rasters): show/hide, order, groups, colormap, range, opacity, a class map's class names (edited in its legend); their values at the cursor and pins, histogram and statistics in **Pixel values** (in the chart's place while a map is shown over its series) |
| Embeddings | **View → Embeddings**: principal components as RGB (of every year, or *local* to the ROI), similarity to the cursor, a pin or the ROI, change between years; see [Embeddings](#embeddings) |
| Add embeddings of the visible area | **Layers** panel → Embeddings (above the basemap): AlphaEarth or TESSERA, years, cell size, visible area or ROI, then **Add embeddings**; progress on the map, the layer comes on top when it is ready |

Clicking a legend entry hides/shows that series together with its trend line. Hovering the chart shows the
date under the pointer: a dashed line, each series' value marked on it, and a card with the values (the ROI's
p10 and p90 under its mean; the class's name for a categorical layer). The main series (the cursor's, else the
ROI's mean, else the last pin's) has an area fading under it; trend lines are dashed; with Lines + markers the
markers are left out when the dates are closer than 7 points.

## Zeit tools

The **Tools** menu lists the algorithms of [Zeit](https://github.com/sacridini/zeit-cdts)
that Janus exposes (step-by-step guides with screenshots on the website:
[LandTrendr](https://sacridini.github.io/janus/landtrendr.html),
[CCDC](https://sacridini.github.io/janus/ccdc.html),
[CODED and the NDFI](https://sacridini.github.io/janus/coded.html),
[BFAST](https://sacridini.github.io/janus/bfast.html),
[Phenology](https://sacridini.github.io/janus/phenology.html),
[the AR(1) trend and the Trend test](https://sacridini.github.io/janus/trend-test.html)):

| Tool | Series | Maps |
|---|---|---|
| LandTrendr | annual (one date per year) | year of detection, magnitude, duration, pre/post value, rate, DSNR of the chosen loss/gain event |
| Mann-Kendall | any (seasonal variant: several dates per year) | significant Sen's slope, slope, p-value, Z, tau, trend class, intercept |
| Emerging hot spots | any, ≥ 3 dates (raster runs) | the pattern (no pattern, 8 kinds of hot spot, 8 of cold spot, named and coloured), the Gi* of every date as a **new layer** (hidden: show it, or hover it for a pixel's Gi* series), the trend of the Gi* (z), the dates a hot / cold spot |
| AR(1) trend | any (harmonics: several dates per year) | significant slope, slope (per year or per time step), p-value, t, its standard error, AR(1) rho, intercept, residual SD |
| BFAST | regular, ≥ 2 dates per year | trend/season break counts, date and magnitude of the largest trend break |
| BFAST Lite | regular, ≥ 2 dates per year | break count, date and magnitude of the largest break, first break date |
| BFAST Monitor | regular, ≥ 2 dates per year | first break date in the monitoring period, magnitude, break yes/no |
| Phenology | ≥ 6 dates per year | start, peak and end of season (day of year), length, peak value, amplitude, fit R², seasons — for a typical year (median), the latest season or a chosen year |
| CCDC | one file per date with blue, green, red, NIR, SWIR1, SWIR2 [+ thermal]; a quality band is recommended | break count, largest break date and magnitude, NDVI change, first/last break, segments |
| CCDC synthetic image | as CCDC | the image CCDC's models predict for a date (*Date*, a decimal year; 0 = the date on the map): every band in the series' units and the quantity shown (e.g. NDVI), without clouds or gaps |
| CODED (degradation) | one file per date with blue, green, red, NIR, SWIR1, SWIR2, ≥ 2 dates per year; a quality band is recommended | strata (forest, non-forest, degradation, deforestation, disturbance), first and last change dates, NDFI change, changes, mean NDFI of the training period |
| NDFI (spectral unmixing) | one file per date with blue, green, red, NIR, SWIR1, SWIR2 | the NDFI of every date as a **new layer** (and, if asked, the GV, NPV, soil and shade fractions), mean and lowest NDFI, observations used |
| Tmask (cloud screening) | one file per date with green and SWIR1, ≥ 2 dates per year | observations flagged and their share; the series shown without them as a **new layer** |
| TWDTW classification | dates | class map (one class per pattern, with a legend), distance, margin to the 2nd class |
| Post-processing (classes) | a categorical layer (one map or a map per date) | the classes cleaned as a **new layer** with the layer's names and colours: each pixel's short excursions removed (A B A becomes A A A), then each date's map through a majority filter and a minimum mapping unit that merges the small patches into the neighbouring class; how many dates of each pixel changed |
| SOM clustering | any | cluster map (the typical series of the cluster under the cursor is drawn on the chart; with samples, each cluster named by them), distance to it |
| k-means clustering | any | cluster map, ordered by the centres' mean value (the centre of the cluster under the cursor is drawn on the chart; with samples, each cluster named by them), distance to it |
| SNIC segmentation | any | segments (a colour each), each segment's mean series as a **new layer**, the segments' **polygons** (GeoPackage, opened as a vector layer) with their size, centre and mean of every value compared |
| Texture (GLCM) | any (raster runs only) | a map per feature of a temporal summary of the shown series in a moving window: the GLCM's contrast, dissimilarity, homogeneity, ASM, energy, correlation, entropy, mean and variance, and the window's mean, standard deviation and Sobel gradient |
| Agreement of change maps | maps of dates from other tools (any series) | consensus year, how many maps agree (and their share), maps with a change, spread of the years |
| Interpolate (regular grid) | dates (a series with real dates) | the series on a regular grid of dates (FORCE's TSA interpolation, as `zeit.interpolate`: from the first date, every *Step* days, 16 by default) as a **new layer** with one band, and one date, per grid date; radial basis functions (an ensemble of kernels, *Kernel widths*), linear, moving average (*Window*) or a robust harmonic fit (*Harmonics*, *Trend*); dates with nothing within reach are empty |
| Temporal metrics (FORCE STM) | any | a map per chosen metric of each pixel's whole series (FORCE's STM, as `zeit.temporal_metrics`): minimum, 5th/10th/25th/median/75th/90th/95th percentile, maximum, range, interquartile range, mean, standard deviation (n - 1), skewness, excess kurtosis, number of observations |
| Fold by period (FORCE) | dates (a series with real dates) | the same metrics by *Period* (year, quarter, month, week or day of the year; the calendar has 365 days, 29 February sharing day 60 with 1 March), one **new layer** per metric with a band per period: by year it opens as a yearly series, the others as stacks of named bands (`Q1`, `Jan`, `week 01`, `doy 001`) |
| Linear trend of a fold (FORCE) | dates (a series with real dates) | FORCE's trend analysis, as `zeit.linear_trend` of `zeit.temporal_metrics` by period: one *Statistic* (mean by default) is folded by *Period* (year by default), a least-squares line is fit over the periods (x = the period's position, so the slope is per year when folded by year; periods without a value count as steps but are skipped), and a map is written per chosen statistic of the fit (slope, offset, gains, R², significance of the slope at *Confidence level* with a two-sided or one-sided test, errors, periods with a value); a pixel run draws the yearly values and the line |
| Change, aftereffect, trend (FORCE CAT) | dates (a series with real dates) | FORCE's CAT, as `zeit.cat` of the same fold: the greatest loss between a period with a value and the previous one (optionally weighed by its recovery, *CHANGE_PENALTY*), when it happened (the year, or the period's number), and the linear trend of the whole fold, before the change and after it, one map per chosen statistic; a pixel run draws the yearly values, the lines before and after and the change |
| Clear-sky observations (FORCE CSO) | dates (a series with real dates) | FORCE's clear-sky observations, as `zeit.clear_observations`: windows of *Window* months from the first day of the first date's month (the last window kept whole), and for each chosen statistic a **new layer** with a band per window, labelled with its first month (`2020-03`, so it opens as a monthly series): the number of valid observations (not missing after the quality masking) and statistics of the gaps in days between them (shortest, longest, mean, quantiles...), the window's edges counting as ends of gaps; a pixel run lists the windows |
| Polar phenology (FORCE) | dates, a regular series (a constant step of whole days over at least 2 years: run **Interpolate** first and use its result) | FORCE's polar land surface phenology, as `zeit.polar_metrics` (Brooks et al. 2020): the 39 metrics of each year's season (dates of its start, middle, end, peak and minima, values, amplitudes, lengths, integrals, rates of rise and fall), one **new layer** per metric with a band per calendar year; the date metrics (`D*`) are days since 1 January of the band's year; the thresholds of the season's start, middle and end (0.2, 0.5, 0.8) and the adaptive start are parameters; a pixel run lists the metrics by year and marks the dates on the chart |
| Standardize (FORCE) | any | the series minus its mean, or also over its standard deviation (z-score), as a **new layer** on the run's dates (`zeit.standardize`) |
| Tasseled Cap (FORCE) | any (real dates; bands blue, green, red, nir, swir1, swir2) | FORCE's Tasseled Cap, as `zeit.tasseled_cap`: brightness, greenness, wetness and FORCE's disturbance (brightness - greenness - wetness of the same matrix, not Healey's index) of each date, in reflectance x 10000; a raster run writes **one series per component** and opens each as a new layer. *Coefficients*: Crist 1985 for every sensor (FORCE's, the default), each date's sensor (TM Crist, ETM+ Huang 2002, OLI Baig 2014, MSI Crist; see below) or Huang 2002 or Baig 2014 for all dates; *Reflectance units* automatic by default |
| Spectral adjustment to Sentinel-2A (FORCE) | any (real dates; bands blue, green, red, nir, swir1, swir2) | Landsat 4-9 or MODIS reflectance on the spectral response of Sentinel-2A (Scheffler et al. 2020, as `zeit.spectral_adjust`): all ten bands, red edge 1-3, broad NIR (B8) and NIR (B8A) included, **one series per band** opened as new layers. *Sensor*: each date's own (default; see below) or one fixed for all dates (LND04..LND09, MOD01 Terra, MOD02 Aqua); *FORCE's first cluster search* reproduces FORCE's integers exactly. Sentinel-2 dates are refused |
| NBAR (c-factor) | any (real dates; at least one of coastal, blue, green, red, rededge1-3, nir, nir08, swir1, swir2, and bands sza, saa, vza, vaa unless the angles come from Sentinel-2's metadata) | nadir BRDF-adjusted reflectance (Roy et al. 2016, 2017, as `zeit.nbar`): each mapped band times the c-factor of the MODIS Ross-Thick / Li-Sparse-Reciprocal model, taking the date's sun and view angles to nadir view and a normalized solar zenith; **one series per band** (and per c-factor with *Also write the c-factors*) opened as new layers, in the input's units. *Normalized solar zenith*: each date's scene mean (default) or a fixed angle; *Sun and view angles from*: four bands of each date or Sentinel-2 granule metadata; *Angle bands' unit*: degrees or hundredths of a degree (see below) |
| ImproPhe (FORCE) | any (real dates; **every band** of each date, the quality band applied) and **another open series** in the same CRS to sharpen | sharpens a coarse series to the pixels of this finer one, as `zeit.improphe` (FORCE's CF- and L2-ImproPhe; Frantz et al. 2016): each pixel takes the weighted mean of the coarse values of the pixels of its neighbourhood that look like it in the fine data. Raster runs only; **a band for each layer (and band) of the coarse series**, on the grid and window of this series, opened as a new layer with the coarse series' dates. *Coarse series*, *The coarse series is* (a field with a layer a year, or scenes), *Seasonal windows*, *Kernel radius* and *Texture radius* (in map units), *Variance kept*, *FORCE's arithmetic*, *Components*; see below |
| Smoothing | any | chart only: the smoothed series (Whittaker or Savitzky-Golay) |

**Mapping the bands of Tasseled Cap and the spectral adjustment.** Both need the six
reflective bands mapped to blue, green, red, nir, swir1 and swir2. For Sentinel-2, map
**B8A** to NIR (FORCE's choice, not B8); for MODIS, map SWIR1 and SWIR2 to bands 6 and 7.

**The sensor of each date** (needed by *Each date's sensor* in Tasseled Cap and by the
spectral adjustment's default) is read from the scene the date came from: the STAC
platform or item its VRT records, else its file name (`LC08_...`, `LT05_...`, `S2B_...`,
`MOD09...`), in FORCE's names (LND04..LND09, MOD01, MOD02, SEN2). A date whose sensor is
not found is an error that names the dates (the same for a Sentinel-2 date in the
spectral adjustment). In that case choose a **fixed** matrix (Crist 1985, Huang 2002 or
Baig 2014 in Tasseled Cap) or a fixed *Sensor* (spectral adjustment), which do not read it.
**Copy Python** gives the Zeit call with `bands=` mapping the six roles to the layer's
bands (Zeit looks for `swir16` and `swir22` where Janus calls them `swir1` and `swir2`) and
`sensor=` with the sensors found; only the observations the quality band keeps are passed.

**Mapping the bands of NBAR.** The tool reads the **four angle bands of each date**, mapped
to the roles `sza`, `saa`, `vza` and `vaa` (solar zenith and azimuth, view zenith and
azimuth), which are bands of the same series as the reflectance: Landsat Collection 2's
SZA, SAA, VZA and VAA bands (the Level-1 angle bands) or angle rasters stacked with the
bands of each date. Map also **every band to normalize** (any of coastal, blue, green, red,
rededge1, rededge2, rededge3, nir (Sentinel-2's B08), nir08 (B8A, OLI's band 5), swir1,
swir2; at least one, or the run stops saying so). Set *Angle bands' unit* to **hundredths
of a degree** for Landsat Collection 2 and HLS (they store `3025` for 30.25 degrees); angles
from Sentinel-2's tile metadata are in degrees. Hundredths read as degrees give a map of
missing values, but degrees read as hundredths give a wrong result without a warning. Each
date's **scene mean** of the solar zenith is taken over the pixels of the run's window whose
four angles are valid (the angles are read once over the whole window before the maps are
computed), so it changes with the window; on the chart there is no scene, and each date is
brought to nadir at the pixel's own sun. A pixel with a zenith outside 0-90 degrees or an
angle without a value is missing. The bands must be reflectance (the factor is a ratio, so
any scale will do, but not Landsat Collection 2 digital numbers with their offset); the
quality band is not applied. HLS is already NBAR. **Copy Python** gives `zeit.nbar` with the
angles as a Dataset (scaled by the unit) and `bands=` mapping the roles.

**NBAR of Sentinel-2 from the tiles' metadata.** Sentinel-2 L2A files carry no angle bands, but
every tile's `MTD_TL.xml` has the sun's and the view angles on a 5 km grid. Set *Sun and view
angles from* to **Sentinel-2 granule metadata (MTD_TL.xml)** and the angle roles need no band
(map only the bands to normalize): the angles of every pixel are computed as Zeit's
`zeit.sentinel2_angles` does, the view angles of the detectors of one band fused cell by cell
(*Sentinel-2 view band*, B06 as HLS does, for every band) and everything interpolated bilinearly
to the pixels (Roy et al. 2017), and *Angle bands' unit* is not used (they are in degrees). Where
a date's metadata is found: in a series made from STAC items (Earth Search's `granule_metadata`
asset, Planetary Computer's `granule-metadata`) the date's VRT records the items' hrefs
(`STAC_GRANULE_METADATA`; Planetary Computer's are read with the same token as its bands); for
local files, in the product the file is in (`X.SAFE/GRANULE/<granule>/MTD_TL.xml`) or an
`MTD_TL.xml` beside the file. A date without metadata stops the run, naming it; so does a
metadata of another date (sensed more than a day from it). A date of several tiles takes the
angles of the first one that has a view angle at the pixel. Pixels outside the tile's grid, or
that no detector sees, are missing. **Copy Python** then gives
`zeit.sentinel2_angles(sources, like=nbar_cube, view_band=...)` (the hrefs or paths, one per date;
Zeit signs Planetary Computer's if `planetary_computer` is installed) on the cube placed on the
files' grid, before `zeit.nbar`.

**ImproPhe: picking the coarse series, and its two modes.** The series in the window (the active
layer) is the **fine** one, whose pixels the output takes; the series to sharpen is **another open
layer**, picked in *Coarse series* (a menu of the other open series with their dates and bands; one in
another CRS is listed but cannot be picked: reproject it first, Tools > Data preparation > Reproject).
The coarse series may be on any grid of the same CRS: each fine pixel takes the coarse pixel its centre
falls in (nearest neighbour, as FORCE's read does), and where the coarse series has no pixel or no value the
output is empty. Each band of a coarse date is a field of its own (the phenology metrics of a year, the
bands of a Landsat scene) and is sharpened with the same neighbours; a quality band of the coarse series is
not one of them, and a coarse series shown through an expression gives its files' bands. The fine series
gives **every band of each date** but its quality band, which masks the dates it refuses (NaN) before the
fine scenes are averaged in the seasonal windows. *The coarse series is*: **a field with a layer a year**
(CF-ImproPhe: a 500 m phenology metric of each year; the years of its dates must differ) is sharpened year by
year with the fine scenes of that year (a year with no fine scene keeps its coarse values), and **the scenes
of a sensor** (L2-ImproPhe: Landsat at 30 m for Sentinel-2 at 10 m) are each sharpened with the seasonal means of
all the fine dates. *Detected* takes several dates in a year for scenes, and asks about a series with one date
a year. The output has a band for each layer (and band) of the coarse series, named by its dates. The radii are in
the map's units and become pixels of this series by truncation (2500 m and 330 m are 250 and 33 pixels of 10 m,
FORCE's defaults): the cost of a pixel grows with the area of the circle, so try 300 to 500 on the preview
or a small ROI first. The window is held whole in memory (the components are of the whole window): a window
needing more than 6 GB is refused with the memory it needs, and *the whole layer* is too large for most
series: choose the ROI or the visible area. The estimate in the window is analytic (pixels, dates, bands, layers
and the circle's area, fitted on runs of three radii). Over the MCP the fine series is `series` and the coarse one
`coarse` of `run_tool`. **Copy Python** reads both series (the fine one over the window, the coarse one whole) into
cubes and calls `zeit.improphe(coarse_cube, fine_cube, by=..., ...)`, checked to give the run's values.

**TWDTW classes** come from the series itself: drop pins on places you know
(forest, crop, pasture...) and give them a class in **Tools > Classification & pattern recognition**
(the window opens on TWDTW): each class's mean series of its samples is its
pattern, and the method is estimated on the samples by place. The distance is that of the R package
twdtw: a pattern may match any stretch of the series, and dates without a value
are left out of each pixel's series. By default time is measured between the
dates (*Time measured*), so patterns should cover the same period as the
series, and dates more than a year apart are never matched (*Max time apart*);
measured between days of the year, a pattern of one season matches that season
in any year.

**CODED** (Bullock et al. 2020) monitors forests with the NDFI of every
observation: a model of the NDFI over a training period (by default the first 3
years; *Monitoring start* moves it), then *Consecutive observations* more than
*Threshold* RMSEs below it are a change. After a change, the land is forest
again (degradation: selective logging, understory fire) when the new model's
mean NDFI is at least *Forest NDFI* (0.5), otherwise deforestation. On the
chart: vertical lines at the changes, and, when the layer shows a normalized
difference, the NDFI of each observation and the training mean. The **NDFI**
tool gives the index itself (Souza et al. 2005: near 1 in closed forest, below
0 on soil and pasture) as a series of the same dates, a new layer on which
LandTrendr, BFAST or the agreement can run.

**Tmask** (Zhu & Woodcock 2014) flags the observations whose green is too bright
(cloud) or whose SWIR is too dark (shadow) for a robust harmonic model of the
pixel's own series: haze and thin clouds a quality band misses. The flagged
dates are marked on the chart; a raster run writes the series shown without
them as a new layer. The model spans the whole series, so after a sudden
lasting change (a clearing) observations may be flagged too: look at such
pixels on the chart.

**SOM clustering** trains a Self-Organizing Map on a sample of the area (rows
spread over it, *Training sample* pixels) and gives every pixel the nearest
neuron: pixels with alike trajectories share a cluster, and neighbouring
clusters are alike. Each pixel needs a value on every date: gaps are filled
linearly in time (or the pixel is left out). Hover the cluster map: the chart
draws the typical series of the cluster under the cursor, in its colour.

**k-means clustering** (Janus' own, as scikit-learn's `KMeans`: k-means++
starts, Lloyd's iterations, the best of *Starts* runs) fits its centres on
the same sample of the area as the SOM, its gaps filled the same way, and
gives every pixel the nearest centre; the clusters are ordered by their
centres' mean value, low to high. Against scikit-learn 1.9 on the same
series (8 kinds of NDVI-like trajectory, 60 dates, 8 clusters, 10 starts):
the same partition (adjusted Rand index 1.0 on 20 000 pixels, 0.99996 on
200 000) and inertia (within 4e-8), 1.2 times as fast on one thread and 1.5
times on four (`tools/bench_kmeans_vs_sklearn.py`,
`bench/kmeans-vs-sklearn.json`).

Run from the Classification window with samples (its *Samples* tab), the SOM
and k-means **name their clusters by the samples in them**: each cluster
takes the class of most of its samples, each place (a polygon, a pin)
counting once however many pixels it has, as in *Forest (cluster 3, 21%)*;
*Forest or Pasture (cluster 2, 9%)* when no class has two thirds of them;
*Cluster 4, 6%, no samples* when none falls in it. The samples are read as
the run reads the area, so a sample is in the cluster its pixel has on the
map.

**SNIC segmentation** (Achanta & Süsstrunk 2017, as `zeit.snic` and R's
`sits_segment`) divides the area into segments of neighbouring pixels whose
whole series are alike: every date of the shown band or index (or, with
*Values compared: Every band*, every band of every date) is one value compared.
Segments grow from seeds every *Seed spacing* pixels on one of R snic's grids;
*Compactness* trades regular shapes for following the data, and is in the
values' units (0.5 for reflectance or an index in 0-1, thousands for
reflectance x 10000). The area is segmented in tiles (*Tile size*) on every
core, and segments never cross a tile's edge. Gaps are filled in time as for the
SOM. The run writes the labels (`snic_labels.tif`, Int32, -1 outside every
segment), each segment's mean series (`snic_mean.tif`, opened as a layer: the
series as objects) and the polygons (`snic_polygons.gpkg`, layer `segments`:
`supercells`, `x`, `y`, `n_pixels` and a column per value compared, named
`date` or `date_band`), opened as a vector layer for interpretation by object.

**Texture (GLCM)** (as `zeit.texture`) maps the texture of the shown series:
first a summary of its dates (*Summary of the dates*: median, mean, minimum,
maximum, standard deviation or amplitude, the 95th minus the 5th percentile),
then, in a *Window* of 7 pixels about each pixel, the grey-level
co-occurrence matrix's properties (Haralick et al. 1973) as scikit-image's
`graycomatrix(symmetric=True, normed=True)` and `graycoprops` give them,
averaged over four directions at the *Pair distance*, the values quantized to
*Grey levels* over the summary's 2nd to 98th percentile — or over a *Fixed
grey-level range* (`min_value` to `max_value`, values outside clipped) so GLCM
features stay comparable across dates and scenes instead of rescaling each run
to its own 2nd–98th percentiles; and three of spfeas's
window statistics (the mean, the standard deviation and the mean Sobel
gradient). Fields, pastures, orchards, plantations and forests differ in
texture where their spectra are alike: the maps are predictors for the
Random Forest (*Beside the series*) and show the grain of a landscape. The
windows need their neighbours, so it runs on the raster only. Zeit's texture
equals scikit-image's to 1e-12, 78 times faster on one thread.

The **agreement** runs on maps Janus already shows, not on the series: check two
or more results whose values are dates (LandTrendr's year of detection; CCDC,
BFAST or CODED dates), from any layer. A date counts by its calendar year, and
maps agree when their years are at most *Tolerance* apart; the consensus year is
the one most maps agree with. The outputs are on the grid of the first map
checked (the others are put on it), as layers of their own.

A break's date (BFAST, BFAST Lite, BFAST Monitor) is that of the first
observation after it, and its magnitude the model after the break minus the
model before it on that date, as in Zeit's `extract_events`.

On the chart, the BFAST family draws its **fitted model** with the breaks:
BFAST, the piecewise linear trend (a segment between trend breaks) plus the
harmonic season (its own between season breaks), and the trend alone, lighter;
BFAST Lite, trend + season refitted between its breaks; BFAST Monitor, the
history's model and, lighter, where it goes over the monitoring period (what
the observations are compared with). Zeit returns the breaks, not the models:
Janus fits them again by least squares, on Zeit's regular time axis.

The **CCDC synthetic image** follows the map: with *Date* 0 its chart marker
(the predicted value, on the CCDC segments) moves with the date shown, and a
raster run predicts the map's date (named in the task's title).

"Regular" means evenly spaced dates (monthly, 16-day...): a missing date must be
a no-data band, not a skipped one. BFAST and BFAST Lite are slow (~2–3 ms per
pixel on all cores): use the visible area or an ROI before a whole scene.

Multiband tools show a **Bands** section in their window: which band of each
date plays each role (guessed from the band names, e.g. `NIR`, `SWIR1`; unnamed
stacks of 6+ bands are taken as Blue, Green, Red, NIR, SWIR1, SWIR2). CCDC,
CODED, the NDFI and Tmask work on reflectance × 10000 internally; reflectance
0–1 and Landsat C2 Level-2 digital numbers are detected and converted
(parameter *Units*, decided once per run). CCDC's model is drawn in the units
of what the layer shows (a band or a normalized difference).

Each tool window has:

- **Parameters**, generated from the tool description sent by Zeit (hover a
  field for help). Tools that do not fit the open series are disabled with the
  reason (e.g. LandTrendr needs an annual series).
- **On the chart**: on as soon as the tool is opened (closing its window takes
  it off): fits the model to the cursor, pin and ROI series and draws it over
  them (LandTrendr segments and vertices, Sen's line, vertical lines at break
  dates); the model's numbers are added to the Statistics table. Several tools
  can be fitted at once (e.g. LandTrendr, Mann-Kendall and the AR(1) trend, or
  phenology and smoothing): each in its own colour and line (solid, dashed,
  dotted), named in the chart's legend (a click there hides that tool's
  models; hiding a series hides its models), the same line shown next to the
  checkbox and over the tool's rows in the Statistics table; changing one
  tool's parameters fits only that tool again. On a series that does not suit
  the tool (e.g. LandTrendr on a monthly series) the checkbox is off and
  disabled, with the reason; it fits again on a series that does. With *All
  visible layers* on the chart, single-band tools are also fitted to the other
  layers' cursor and pin series. **Python...** gives the calls of every tool
  fitted on the series.
- **Estimated run time** for the chosen scope, measured by Zeit on samples of
  the series (a fixed cost per block plus a cost per pixel, and the fit of
  tools that learn from a sample, such as the SOM; reading the data is not
  included).
- **Run on the raster**: whole image, visible area or ROI; **Only** everywhere
  or *where X is not 0*, X a layer on the series' grid (a vector layer
  rasterized, a class map): its pixels 0 or without a value are left out and
  have no value in the outputs. The run happens in
  the background on the processing threads of [Settings](#settings)
  (every logical core but 2 by default), with progress and cancel in
  **Tools → Tasks**. Outputs are GeoTIFFs (default folder
  `%LOCALAPPDATA%\Janus\results`) loaded over the map as layers of their own
  in the Layers panel (the first output shown, the others hidden); cells
  without an event are transparent. Series
  outputs (the NDFI, a screened series) are one file with a band per date,
  added as a layer over the others (the active layer stays).
- **Preview** (under Run): the tool on the ROI, or without one on at most
  256 x 256 px at the centre of the view, in a folder of the work folder; its
  maps open as layers marked *preview* (the badge in the Layers panel), its
  window dashed on the map (*Preview...* while it runs), and the next preview
  replaces them (their folder deleted). **Auto-preview** previews again a moment
  after a parameter changes, when a preview is estimated to take 3 s or less;
  the window warns when the parameters changed since the preview shown. Closing
  the tool's window removes its preview; **Run** then runs on the whole scope
  as before.
- **A log of every raster run**, `job.log` in the run's results folder (next to
  `job.json` and the outputs): the tool, its parameters, window and threads,
  the progress (every 10% or 5 s), each output, and how it ended (with the
  error, if any). **Tools → Log** shows it while it grows (pick the run in the
  list), as does the **Log** button of each task.
- **Provenance of every result**, `provenance.json` in the run's folder (Zeit
  tools, deep learning models applied, the raster calculator): the tool, the
  versions of Janus and Zeit (zeit-core's revision), when it ran and for how
  long, how it ended, the series it read (its files, the band, index or
  expression shown, the quality mask), the scope and the window in pixels, the
  parameters (those not at the tool's default named), what else it took (the
  model's file and post-processing, the calculator's text and layers) and the
  files it wrote. A result's menu in the Layers panel (a run's map, or a series
  a run or the calculator wrote) gives **Provenance...** (all of it in a window,
  the changed parameters in the accent colour), **Run again with these
  parameters...** (the tool's window with them and the same scope; on the same
  series, the scope *The run's window* is the very window it ran on, even if
  the ROI has moved since), **Python of the run...** (the run's code in the
  Python history's editor: a Zeit tool's `rerun.py` is a few lines of zeit-cdts:
  `zeit.load_raster` reads the series over the run's window from its files, the
  tool's call has the parameters that are not Zeit's defaults, and
  `zeit.save_raster` writes every map it returns (a folder of GeoTIFFs for a
  result of several maps); Reproject, resample, clip, Rasterize, Polygonize,
  Zonal statistics, Regularize, Build series, Build VRT and the calculator's simple
  expressions have a `rerun.py` too, see [Python history](#python-history))
  and **Open folder**.

### Tuning on samples

The window of a tool that gives change dates (LandTrendr, CCDC, S-CCD, BFAST,
BFAST Lite, BFAST Monitor, CODED, EWMACD, BEAST) has **Tune on samples...** beside
*Reset to defaults*: it searches the tool's parameters on reference points, with
the tool's own pixel kernel (the date the map would show at each point), instead
of by eye on a few pins. Algorithms and settings give very different maps of
disturbance on the same area (Cohen et al. 2017, *Forests* 8: 98).

- **Reference.** Either the **calibration points of the open validation or
  interpretation project** (a point with a change label has the year of its
  earliest change, one with a "no change" label none; *What each label means*
  translates the project's labels to change, no change or left out, starting from
  the translation of its map of events), or a **vector layer with a date field**
  (a year or a date such as `2018-05-12`; empty = no change; a text that is not a
  date is left out and reported). *Years* is the window in which a change counts, in
  the reference and in the map; *Dates within +-* the tolerance.
- **The split.** The points that tune a tool must not estimate the accuracy too, or
  the accuracy would come out optimistic. *Make a calibration split* draws, inside
  each stratum, a share of the project's points (30% by default, reproducible by its
  seed) that calibrate; the accuracy uses the rest with the same stratum weights
  (still a stratified random sample, with larger errors), and the Accuracy tab says
  "N points calibrate a tool (left out)". The split is saved in the project. The
  accuracy points themselves are refused, with the reason. A layer of other points
  needs no split.
- **Search.** The parameters that vary, three or four by default (the ones the
  literature finds most influential; hover for the id and the scale), each with its
  range (log scale where it matters) or its options, both editable; *Sets* (200 by
  default) of a Latin hypercube over them, plus the defaults and the current values;
  the seed; and, with a project, *Weight by strata* (each point counts for its
  stratum's area over the points drawn in it). The points' series are read once at
  full resolution (the bands too, for the tools that read them), one set is timed,
  and the estimate ("~25 s on 4 threads") is shown beside **Run**. The search is a
  task (**Tools > Tasks**: progress and Cancel) on the processing threads of
  Settings.
- **Results.** The table of sets, best first by the dated F1 (a change found at the
  wrong date counts as both an omission and a false change), with omission,
  commission, F1, the share of dates within the tolerance and the mean date error;
  the defaults and the current values are marked. The omission x commission scatter
  has the Pareto front joined. Clicking a row or a point tries that set: its
  parameters go into the tool's window, so the chart and the pins fit with them at
  once. **Use these parameters** keeps them; **Back to the current** (or closing the
  window) restores the earlier ones. *Which parameters matter* shows the partial rank
  correlation of each varied parameter with the dated F1, in bars; *Optimism* gives
  the held-out score of a 5-fold check (the best set chosen on four fifths of the
  points, scored on the fifth left out) beside the best set's own, which shows how
  much the choice fitted the points. With fewer than 30 points with a change the
  scores are unreliable, and the window says so.
- **Provenance.** A run whose parameters were kept from a tuning has a
  `calibration` entry in its `provenance.json`: the reference (project file or
  layer and field), the number of points, the split's fraction and seed, the year
  window, the tolerance, the number of sets and the seed, the set chosen and its
  scores. The run's folder also has `tune.py`, and the run's entry in the
  [Python history](#python-history) shows it before the run's own script.
- **The search in Python.** **Copy Python** (beside *Use these parameters*) copies a
  script with zeit-cdts that redoes the search outside Janus: it reads each
  reference point's series as the script of a pin does (`zeit.load_raster(...,
  pixel=(col, row))`), writes out every set with the values the search sampled (so
  it needs no random generator to match), runs the tool's Zeit call once per set on
  all the points together (`zeit.landtrendr`, `zeit.bfast`, `zeit.bfast_lite`,
  `zeit.bfast_monitor`, `zeit.ewmacd`), takes the calendar year of the change the map
  would show from the result, scores it with the same definitions as the window
  (omission, commission, F1, the dated F1, dates within the tolerance, mean date
  error), prints the table in the window's order and says how far its dated F1 is
  from Janus's. It is commented and runs as it is (`SEARCH = False` skips the loop).
  The tools of bands (CCDC, S-CCD, CODED) and BEAST have no Python loop yet.
- **From an assistant.** The MCP tool `tune_tool` (see [MCP server](#mcp-server))
  runs the same search without the window: `tool`, `series`, `reference` (a
  validation project, whose calibration split is used and which is refused without
  one, or a vector file with its `field`), `years`, `tolerance`, `k` (folds of the
  optimism), `n_sets`, `vary` (default: the tool's three or four default
  parameters), `ranges`, `params`, `seed`, `threads` (at most the server's). It
  answers the sets sorted (parameters and scores), `pareto_front` (the numbers of the
  sets on the front), `which_parameters_matter` (the partial rank correlation with
  the dated F1), `optimism`, `few_changes` and the time, and writes `tune.json` and
  `tune.py` in the folder.

### Python history

**Tools → Python history...** lists every processing run that finished, newest
first, as Python: a Zeit tool's run, the calculator's results, Reproject,
resample, clip, Rasterize, Polygonize, Zonal statistics, Regularize and the
other tools that keep a provenance. Opening, viewing and closing layers do not
count, nor runs cancelled or failed. The history is kept between sessions
(`history.jsonl` in Janus' settings folder, the last 5000 runs), and an entry
stays when its run's folder is deleted.

Each entry's code starts with what ran (Janus' version, the tool, when, the
series and scope, the run's folder and files). Then it has one of two kinds of code:

- **A script** (`rerun.py`, also written beside the run): a Zeit tool's run
  reads the series over the run's window and makes the same Zeit calls with
  the same parameters. The other tools' scripts are as short as Zeit lets
  them be, because it does the work (`zeit.load_raster` reads, warps, scales
  and masks, `zeit.save_raster` writes), and carry only the branches their run
  took and the arguments that are not Zeit's defaults. They ask for
  `pip install "zeit-cdts>=3.2"` in their first lines. Reproject, resample, clip
  is `load_raster(file, crs=, res=, tap=, extent=, cutline=, nodata=, dtype=,
  resampling=)` and `save_raster` for each file (`nodata="source"` leaves the
  cells outside the footprint as gdalwarp leaves them: 0, or the file's no
  data); only an extent together with a cutline, an extent in another CRS than
  the result's, a new CRS with an extent or a cutline and no pixel size, or a
  resampling or type Zeit does not have stay `gdal.Warp` with gdalwarp's
  options (that script needs GDAL's Python bindings). Rasterize is
  `zeit.rasterize` on the series' first file's grid and `save_raster`, a text
  attribute with its class names and the Tableau 20 colours as Janus writes
  them. Polygonize is `zeit.polygonize` (the same polygons and simplification,
  the minimum area through `mmu_sieve`, geodesic areas and perimeters, the
  mean of another map) into a GeoPackage of the same columns. Zonal statistics
  is `zeit.zonal_stats` or `zeit.zonal_areas` (each feature burned alone, the
  transitions) and `to_csv`: the same tables, pixel areas as Janus measures
  them. Regularize is `zeit.regularize_time_series` (median, medoid or
  clearest; gaps filled linearly or by a Whittaker curve, up to a largest gap)
  over the series read by `load_raster` of its files on their dates (bands by
  role, `scale=True` for each band's own scale and offset, the quality band
  with `qa=` and `qa_rule=`, `zeit.normalized_difference`); an expression
  stays numpy, date by date. Build series is `zeit.build_vrt` (tiles mosaicked,
  bands stacked and named, the Sentinel-2 wavelengths), with no GDAL bindings;
  so is Build VRT (no script for a stack with a file of several bands).
  The calculator's expressions without reductions over time or stages, on
  layers of the same grid, read the inputs with `load_raster` as Janus' VRTs
  read them (each band's scale and offset applied with `scale=True`) and
  compute the expression in numpy, date by date, written by `save_raster`. Each
  script writes its files in a `python` folder of the run, and the UI self-test
  checks that they equal Janus' own (rasters value for value, GeoPackages
  feature for feature, tables cell for cell; the calculator within 1e-5, as
  Janus computes in float32).
- **The run as data** (*as data* in the list), for the tools that have no
  script yet: the parameters, inputs, window and outputs as Python values,
  with the equivalent command when there is one.

The editor beside the list colours the code and can be edited: **Copy**,
**Save .py...**, **Save notebook...** (a Jupyter notebook), **Revert** (back to
the run's code), **Open folder**, **Provenance** and **Remove** (the entry
only). **All as .py...** and **All as notebook...** write the entries shown
(the filter on top searches tools, folders and code) as one script with a
`# %%` cell per run, or one notebook; **Clear history...** empties it. The
chart's and the validation's **Python...** buttons show their code in the
same editor, without adding it to the history.

How it works: Zeit's methods are compiled into Janus: zeit-core (the Rust core
of [Zeit](https://github.com/sacridini/zeit-cdts)) with what Zeit's Python adds
around it (bands by role, the NDFI's unmixing, the BFAST family's refits...),
giving the same numbers as Zeit's Python API (the tests compare them tool by
tool). A fit of the chart's series takes under a millisecond, so models follow
the cursor; a raster run reads the series in bands of rows (from the
full-resolution cache when it has the dates) and computes them on every
processing thread. Nothing starts at startup and no Python runs.

## Time series analysis (FORCE)

A worked example, with what each map says and does not say, is in the guide
[Time series analysis](https://sacridini.github.io/janus/tsa.html).

**Tools → Time series analysis (FORCE)...** is FORCE's TSA as a chain rather than
a list of tools. It runs the eight tools of the Tools menu that make it, with the
parameters their own windows hold (change a parameter in either place, the other
sees it), in this order:

1. **Clear-sky observations**, on the raw series (its quality band is read here);
2. **Interpolate**, on the raw series: the analysis series, on a regular grid of dates;
3. **Standardize**, on the analysis series;
4. **Temporal metrics**, **Fold by period**, **Linear trend of a fold**, **Change,
   aftereffect, trend** and **Polar phenology**, each on the analysis series.

The default is Interpolate, Temporal metrics and Fold; a step is a checkbox. The
steps after Interpolate or Standardize read the series they write (their GeoTIFF,
opened again as a series), so the chain gives what FORCE's TSA gives, and the
numbers are those of the tools run one after the other. A step the series cannot
take (Polar phenology needs a regular series) is left out and said so.

The window has three tabs:

- **Input**: the series the chain runs on (the active layer): how many dates, from
  and to, whether they are regular or irregular (Interpolate puts irregular dates
  on a regular grid), the band shown and the quality band, or that there is none.
- **Steps**: the eight steps with their parameters (the same fields as the tool's
  window), the reason when the series cannot take one, the **pixel chart** and
  **To look at**.
- **Output**: the scope (the whole image, the visible area or the ROI), the output
  folder, **Run**, **Copy Python**, the task's progress and, once it is done,
  **Use in Classification**.

**To look at** reads the dates and the parameters of the steps that are on, before
anything runs: a year inside the series with few dates, a first or last year only
partly covered (for the steps that read years), an Interpolate grid denser or much
coarser than the dates, a missing quality band (Clear-sky observations counts
every date as clear), a trend over fewer than five years, a step the series cannot
take and a chain with nothing on. Each is a coloured dot (information, something to
look at, something that stops a step); the Steps tab shows how many need a look.

The **pixel chart** (Steps tab) follows the pixel last hovered on the map and runs
the chain on it: the observations (grey, and in the series' colour where the
quality band keeps them), the analysis series as a line on Interpolate's grid, and
the overlays of the steps that have them (the trend's line, the fold's values, the
polar phenology's dates, as marks on the series), each in its own colour under the step's name; the steps
that gave no chart or failed are listed under it. Temporal metrics and Clear-sky
observations give rows only, no overlay. It is computed off the interface's
thread, and again when a parameter changes.

**Run** is **one task** (Tools → Tasks), in a folder of its own,
`<series>_tsa_<time>`, with a subfolder per step (`01_interpolate`,
`02_temporal_metrics`, `03_fold`...): each has its `job.json`, `job.log`,
`provenance.json` and `rerun.py` and its outputs, as the tool's own run has. The
folder itself has the chain's `provenance.json` (the steps with their parameters
and folders, the series, the scope, the versions, how it ended; its result layers
open it with **Provenance...**, and **Run again with these parameters...** turns
the same steps and scope on in this window), `rerun.py` and `job.log`. The maps
(Temporal metrics, Linear trend, CAT) arrive as result layers and the series
(Interpolate, Standardize, Fold, Polar phenology, Clear-sky observations) as
layers named after their files (`fold_f_mean`), the maps by their step
(`Temporal metrics (FORCE STM): Mean`); the active layer does not change.

**Copy Python** copies one script that does in Zeit what the chain does on this
series and scope, even before it runs: the series read once with `zeit.load_raster`,
each step's call (those of the tools' own scripts; the steps after Interpolate and
Standardize read the variable `analysis`) and every result written with
`zeit.save_raster`, named by its step.
It is the same script the run keeps as the folder's `rerun.py`.

**Use in Classification** (a menu of the series the chain wrote: the interpolated,
the standardized, the metrics by period, the phenology by year) makes the one
chosen the active layer and opens the [Classification](#classification-random-forest-twdtw-embeddings-som-k-means-networks)
window: it reads the dates of the active series as its features, so the samples
are classified on the chain's series instead of the observations.

`--window tsa` opens the window on the Steps tab (the defaults on the whole
image); `--window tsa-run` also runs the chain.

## Analysis-ready data (FORCE)

**Tools → Analysis-ready data (FORCE)...** is FORCE's Level 2 as a chain: the
reflectance of each date brought to nadir view, the sensors put on one spectral
response, and from that harmonized series a product or a sharper series. It runs
the four tools of the Tools menu that make it, with the parameters their own
windows hold, in this order:

1. **NBAR (c-factor)**, on the series' bands by role and the four angle bands (or
   the angles of Sentinel-2's granule metadata): the series of every band;
2. **Spectral adjustment to Sentinel-2A**, on NBAR's bands (or the series' own when
   NBAR is off): ten bands, Sentinel-2A's;
3. **Tasseled Cap**, on the harmonized series' six reflective bands: a series per
   component;
4. **ImproPhe**, with the harmonized series as the fine one and another open series
   (picked in its form) as the coarse one.

NBAR and the adjustment together are the **harmonized series**. The default is those
two; a step is a checkbox, and a step the series cannot take (NBAR without angle
bands or granule metadata, the adjustment or Tasseled Cap without the six
reflective bands mapped, ImproPhe without a coarse series or in another CRS) is left
out and said so: the rest of the chain still runs on what is left.

**The series between the steps.** NBAR and the adjustment write **one series per
band**, and the step after them reads **one series with several bands a date**.
Between the steps the per-band series are assembled into a multiband series (one VRT
a date, a band from each file), which is also the chain's output called *Harmonized
series* that you open and use in the other tools. What it carries from the series
the chain started from: each band's role as its description (`blue`, `nir`... so
the roles map by themselves; the adjustment's broad NIR is `nir broad`), the quality
band and its rule as the raw series has them (the raw values, cut to the run's
window), each date's file name and its STAC metadata (platform, items, collection,
granule metadata, the signature of Planetary Computer's containers), so that each
date's sensor and angles are found as in the raw series. The angle bands, which NBAR
consumed, are not carried.

The window has three tabs:

- **Input**: the series (the active layer), its dates, the bands by role (the six
  reflective and the four angles; they are mapped in each tool's own window), the
  quality band, each date's sensor and how many dates have Sentinel-2 granule
  metadata.
- **Steps**: the four steps with their parameters (the same fields as the tool's
  window), the reason when the series cannot take one, and **To look at**.
- **Output**: the scope (the whole image, the visible area or the ROI), the output
  folder, **Run**, **Copy Python**, the preview, the task's progress and, once it is
  done, **Use in Time series analysis**.

**To look at** reads the dates' files and the parameters of the steps that are on,
before anything runs: dates with no sensor where a step reads it (the file name or
the STAC platform say none), Sentinel-2 dates in the spectral adjustment (it takes
Landsat and MODIS to Sentinel-2A and stops at one), NBAR from granule metadata that
some dates lack, HLS dates under NBAR (HLS v2 is already normalised), a band shown
whose values do not fit the units a step is told (digital numbers?), the steps the
series cannot take, a missing quality band and a chain with nothing on. Each is a
coloured dot (information, something to look at, something that stops a step); the
Steps tab shows how many need a look.

**Run** is **one task** (Tools → Tasks), in a folder of its own,
`<series>_ard_<time>`, with a subfolder per step that ran (`01_nbar`,
`02_spectral_adjust`, `03_tasseled_cap`...): each has its `job.json`, `job.log`,
`provenance.json` and `rerun.py` and its outputs, and the harmonized series is the
`series` folder of the step that made it (the last of NBAR and the adjustment). The
folder itself has the chain's `provenance.json` (the steps with their parameters and
folders, the steps left out and why, the series, the scope, the window, how it ended
and its outputs; its result layers open it with **Provenance...**, and **Run again
with these parameters...** turns the same steps and scope on in this window),
`rerun.py` and `job.log`. The series of each band are files only; the harmonized
series and the series of Tasseled Cap and ImproPhe open as layers, named by their
step; the active layer does not change.

**Preview on the ROI** runs the chain on the ROI alone, into a folder of its own that
is removed with the preview, and shows the series at the left of the map's swipe and
the harmonized series at its right, on the date shown (the preview's window is the
dashed outline). A preview writes no provenance, as the tools' previews do. **Turn
the preview off** removes its layers, the swipe and its folder, and so does running
the chain, another tool's preview or closing the series.

**Copy Python** copies one script that does in Zeit what the chain does on this
series and scope, even before it runs: Zeit's `load_raster` reads the series, then NBAR's
call, the adjustment's, Tasseled Cap's and ImproPhe's, each as the tools' own
scripts write them, and every result written with `save_raster` under its step's name. Where the chain
assembles the per-band series, the script has a DataArray `harmonized` (NBAR's
result, or the adjustment's with its ten bands renamed by role): the steps after
read their bands from it and the quality band and the dates from the raw series, as
the chain's files carry them. ImproPhe reads the coarse series from its files. A step
the series cannot take is a comment. It is the same script the run keeps as the
folder's `rerun.py`.

**Use in Time series analysis** makes the harmonized series the active layer
(opening it first if it is not) and opens the [Time series analysis](#time-series-analysis-force)
window on it.

`--window ard` opens the window on the Steps tab (the defaults on the whole image);
`--window ard-run` also runs the chain.

## Classification (Random Forest, TWDTW, embeddings, SOM, k-means, networks)

**Tools > Classification & pattern recognition > Classification** trains a model on samples you
already have in Janus and classifies every pixel by its whole series, without
Python: a **Random Forest** (Breiman 2001; the first in the list: quick, on the
CPU, good with few samples), **TempCNN** (Pelletier et al. 2019: convolutions
over time) or **L-TAE** (Garnot & Landrieu 2020: attention over the dates), the
networks as the authors built them (written from their papers and reference
code, with their training settings), trained and applied on the GPU (the same wgpu as the map; the CPU
without one).

- **Samples** from the *interpretation's labels*, a *validation project's*
  references (the adjudicated label, else the interpreters' when they agree),
  a *vector layer's* class column (points, or polygons: their centre, each
  pixel inside up to a number, or the mean of their pixels; SNIC's segments
  are such polygons), or *pins* given a class in the window (the source the
  window opens on). The classes keep the label set's order.
- **Pins by class** (source *Pins*): a list of classes (type a name, *Add*;
  its colour, its count of pins; *x* removes it), the class **new pins** get
  (a click on the map drops a pin of it: drop a class's pins one after the
  other), the pins without a class given one at once; *Coloured by class*
  gives each pin its class's colour, the one the class map will show. A new
  class takes the first colour no other class has, from a palette of
  colours each as unlike those before it as can be (Tableau 10's, then
  Glasbey's farthest in CIELAB); a click on a class's colour picks another.
  The project and undo keep each pin's class and each class's colour.
- **One window for every classifier**, the method chosen in it (tab
  *Method*), on the same samples and their quality check:
  - *learned from the samples*: the Random Forest and the networks below;
  - *matched to each class's series*: **TWDTW** (Zeit's): each class's
    **mean series of its samples** is its pattern (no pin to pick per class:
    every sample counts), with its settings (time weight, time measured, max
    distance); *Classify the cursor, pins and ROI on the chart* gives each
    series its class as it is fitted; *Apply* runs it on the raster (whole
    image, visible area or ROI, its preview);
  - *on a layer of embeddings*: the Embeddings panel's **logistic regression
    or nearest centroid**, fitted on the samples' vectors in the year shown;
    *Apply* makes the samples the layer's classes and shows its Classes view;
  - *without samples*: the **Self-Organizing Map** (Zeit's) and **k-means**,
    run from *Apply*; with samples, each cluster is named by the class of most
    of the samples in it (*Names of the clusters* in the Method tab, the last
    run's clusters below it).
  Tools > Classification & pattern recognition > TWDTW, SOM and k-means open this window on them. TWDTW and
  the embeddings' classifier are **estimated on the samples** as the forest
  is, cross-validated by place (5 folds; at most 3000 samples classified):
  the estimated accuracy, kappa, the confusion matrix (with the samples left
  unclassified) and each class's accuracy, the forest's check beside it, so
  the methods are compared on the same samples (s2ro, 54 pins of three
  classes: TWDTW 91 %, the forest 96 %).
- The window has three tabs: **Samples** (where they come from and their
  quality), **Method** (the method, the values, its settings, its training or
  estimate) and **Apply**. It
  opens as wide as half the screen and lays the Samples tab in two columns
  when there is room, in one when narrow; every list scrolls in a box of its
  own, so the window never grows past the screen.
- **The samples' quality, as they are gathered**: whenever the samples change
  (a pin dropped or moved to a class, a polygon labelled), after a short pause
  and in the background, Janus reads the new places' series (each pixel once)
  and grows quick forests cross-validated **by place** (each sample classified
  by forests that never saw its place, 5 folds, 60 trees each). It shows:
  - a summary: the samples, the classes, the **estimated accuracy** (with a
    small curve of it as the samples grew), the warnings, and the verdict on
    the **last pin dropped** ("looks like Pasture, 92 %", or "looks more like
    Soy: check it");
  - the **classes**: samples and places, their balance, each class's accuracy
    and the class it is most often taken for (a click shows its samples);
  - **what to look at**, the worst first: samples that look like another class
    (mislabelled, or a mixed place: their pins ringed in red on the map),
    samples of different classes on the same pixel, classes of few samples or
    few places, unbalanced classes, classes taken for one another, samples
    left out for too few dates with a value (a click shows those samples),
    and **bunched samples**: with 10 places or more, the forests are
    cross-validated again on kNNDM folds (as far from the training as the map
    is from the samples); an accuracy 5 points below the place-by-place one or
    more ("somewhat bunched"; 10 points: "bunched") says that the samples
    cover the area unevenly and the map far from them will do worse: samples
    from the places left out help. The summary shows it as the accuracy
    *far from the samples*;
  - each class's **typical series**: its mean and p10-p90 band on each date
    (of the value chosen), where the classes part and where they overlap;
  - the **samples' table**: each pin or place with its class (a pin's changed
    there), how well it **fits its class** (its class's probability, or the
    class it looks like), its share of dates with a value, *>* to go to it and
    *x* to remove a pin; filtered (all, those that look like another class, on
    a shared pixel, without a class, a class) and sorted (in order, least
    fitting first, by class). Only the rows seen are drawn: thousands of
    samples scroll smoothly.
  The estimate guides the gathering; the training's validation is the
  measure. `--window classification` opens it on the pins; `--pin X,Y,CLASS`
  drops a pin of a class.
- **Values read on each date**: the series shown (the band or normalized
  difference, the quality band applied) and, with several bands per date, any
  of the source bands (screened by the quality band too). Gaps are filled
  linearly in time; pixels with values on fewer than *Min dates with a value*
  are left out. Each value is scaled by its 2-98 % quantiles of the samples
  (sits' normalization).
- **Training** (a task in Tools > Tasks, cancellable): a validation share split
  off each class or, for TempCNN, by place (seeded; 20 %), Adam at 1e-3 (TempCNN:
  batches of 32, up to 150 epochs, patience 20, no decay of the rate; L-TAE:
  batches of 128, 100 epochs), the classes optionally weighed, early stopping
  on the validation loss (*Patience*); the model of the best validation loss is
  kept. With few samples
  the batch is made smaller, so that an epoch has at least 8 batches (with
  fewer, the batch normalizations' statistics are too rough and the model
  classifies everything alike). The window draws the loss and accuracy curves
  and, at the end, the validation samples' confusion matrix with the user's and
  producer's accuracies.
- **Random Forest**: *Trees* (500), the *values tried at each split* (auto:
  the square root of their number, a date's values each a value), the
  *samples in a leaf at least* (1) and the *depth at most* (no limit), as
  R's randomForest and ranger and scikit-learn's defaults: each tree grown on a
  bootstrap sample, each split the best by the Gini impurity among the values
  drawn, a pixel's probabilities the mean of its leaves' class shares over the
  trees. The validation share is held out by **whole places** (all of a
  polygon's pixels on one side), so the accuracy is that of places the forest
  never saw; the **out-of-bag** accuracy (each sample by the trees that did
  not see it) is drawn beside it as the trees grow. At the end, the
  **importance of each date** (the mean decrease of the impurity, summing to
  1; by value too, with several): the dates that tell the classes apart. With
  *Importance: by permutation too*, also the out-of-bag accuracy lost when a
  value is shuffled (each tree's out-of-bag samples classified again, ranger's
  `importance = "permutation"`, unscaled), which does not favour values of many
  levels; the trees take about twice as long. With *Weigh the classes* ticked
  (matching the neural networks), each class is weighted inversely to its share
  of the training samples, so rare classes count more in Gini splits and leaf
  probabilities. The trees grow on the CPU's threads, each from its own seed: the same forest
  whatever the threads. Against scikit-learn and R's randomForest on the same
  samples (`tools/bench_forest.py`, 500 trees each),
  the same test accuracy within a point (the mean of 3 seeds: 0.904, 0.907
  and 0.903 on sits' MODIS NDVI samples; 0.865, 0.875 and 0.875 on its
  Landsat-8 of Rondonia, where one of the 32 test samples is 3 points; 0.827,
  0.826 and 0.825 on 20,000 made-up samples of 64 values); grown 3.5 times
  faster than scikit-learn and 2.5 times faster than randomForest on one thread
  (19 s, 66 s and 47 s on the 20,000 samples), 5.4 s on four threads
  (scikit-learn 16.7 s); the test samples classified as fast as they are on
  one thread, 1.4 times faster on four. Against ranger 0.18 too: the same
  accuracy within a point, grown 2.8 times faster on one thread (56 s) and 2.3
  on four (14 s); with the importance by permutation, 39 s on one thread
  against ranger's 93 s and randomForest's 126 s, the same ten most important
  values as randomForest's and nine of ranger's (Spearman 0.90 and 0.85 over
  the 64, the uninformative ones near 0 in any order; 0.95 to 0.99 on sits'
  samples).
- **Validation** (the settings of the forest and the networks): how the places
  are held out, so that the accuracy is not that of places next to those the
  model learned from (blockCV, Valavi et al. 2019; CAST's kNNDM, Linnenbrink et
  al. 2024; as Zeit's `spatial_folds`). Each place (a polygon, a pin) is a
  point, its pixels' middle, in metres.
  - *kNNDM* (the default, *recommended*): see below. If its folds cannot be
    made (too few places, no coordinates), the training says so and holds out
    whole places at random instead.
  - *Whole places at random*: the validation share of each class's places.
  - *Spatial blocks*: a grid of hexagons or squares, the blocks dealt into
    *Folds* at random (the most even of 100 draws, each fold near a k-th of
    each class's places), in rows, or as a checkerboard (squares, 2 folds).
    Their size is given, or found from the values read: the median range of
    the spatial autocorrelation of up to 12 dates' values, semivariograms of
    2000 pixels drawn at random, each the spherical, exponential or Gaussian
    model that fits best (blockCV's `cv_spatial_autocor`, zeit-core's
    variogram).
  - *Buffer around the places tested*: the validation share of the places,
    and the places within the distance of them out of the training too
    (blockCV's `cv_buffer`).
  - *Clusters (k-means)*: the places' mean values, standardised, in k
    clusters (blockCV's `cv_cluster`): a validation of conditions the model
    has not seen; or, *measured on the map*, their positions (a fold's places
    together).
  - *kNNDM*: the places grouped by Ward's hierarchical clustering (k-means
    beyond 4000 places, or chosen) into q clusters, merged into k folds of
    about equal size, for q from k to the number of places; kept, the folds
    whose distances from each place to the nearest place of another fold are
    distributed most like those from the map (a grid of about 1000 cells) to
    the nearest place. The window draws the three distributions, as CAST's
    plot of `knndm`. *Measured between the values* (CAST's and Zeit's
    `space="feature"`): the distances between the places' series (each date's
    bands, standardised by the places'), and from the series of about 1000
    pixels of the area to the most alike place: a validation of values the
    model has not seen, wherever they are.

  With folds, the **forest is cross-validated**: a forest for each fold,
  grown on the others, predicts its samples (the confusion matrix is of every
  sample), and the forest kept is grown on all of them. A **network** is
  **cross-validated** too (*Cross-validate*, on by default; k+1 trainings): a
  network for each fold, trained on the others and stopping early on places
  of its own training, predicts its fold, and the confusion matrix is of
  every sample; the network kept validates, and stops early, on one fold (the
  one whose classes the others keep best), its accuracy there shown beside.
  Off, the network is only trained on that split. The area of applicability takes the folds as CAST does (each
  sample's dissimilarity to the samples of the other folds), and its error
  profile the cross-validation's predictions. *Show the folds on the map*
  makes them now and opens them as a vector layer coloured by fold (the
  blocks and the places; written as a GeoPackage in the results folder's
  `folds`); a training writes its folds beside the model
  (`<model>.folds.gpkg`). Spatial folds choose a model and calibrate its
  area of applicability; a map's accuracy is still estimated from a
  probability sample (Validation & uncertainty; Wadoux et al. 2021). Against
  Zeit's `spatial_folds` on the same points (`crates/janus-ml/tests/folds_zeit.rs`):
  the same blocks in rows and as a checkerboard, the same buffers, Ward's
  clusters as scipy's, k-means as tight as scikit-learn's, and kNNDM's folds
  as near the map's distances (W 130.4 against 129.7, from different random
  draws) in 0.03 s against 0.07 s (k-means: 1.0 s against 3.2 s), for 1000
  places.
- **What this means** (the Model tab, after a training, or a model opened):
  the validation read in plain words, the most pressing first: how good the
  accuracy is (good from 85 %, fair from 70 %) and how it was measured (as
  far from the training as the map, on places at random, or on pixels of the
  places learned from); with fewer than 100 validation samples, the range
  the accuracy could be in (95 %); each class found less than 70 % of the
  time and the class it is taken for, with what to do (samples of both, from
  more places, where they differ; or join them); a network that learned its
  samples by heart (15 points more on them than on the others); a forest
  whose out-of-bag accuracy is far above its spatial one (neighbouring
  samples alike); kNNDM suggested when the validation was not spatial; and
  that the map's own accuracy comes from a probability sample.
- **Beside the series** (the forest's settings): rasters on the series' grid
  read as further predictors, one value each a sample after its series'
  values: the maps of runs on the series (**Texture (GLCM)**'s above all, see
  below) and single rasters open of its size (a DEM, a distance map). A
  raster may cover part of the series (a run's ROI) but must have its pixel
  size and be aligned with it; pixels without a value in one are left out. A
  polygon's mean takes their mean too. The model keeps their files' paths and
  reads them again when it is applied; their importance is listed after the
  dates'.
- **The model** is kept in a `.janusmodel` file (in the results folder's
  `models`): its weights and what applying it needs (the architecture, the
  values and dates, the scaling, the classes and their colours, the samples and
  the training's history). *Open a model...* applies one to another series of
  the same number of dates and the same values (bands by name); the window says
  what does not fit.
- **Apply** to the whole image, the visible area or the ROI: the class map
  (Byte, with the classes' colours and names in the file), the probability of
  the class given and the uncertainty (the entropy over that of equal
  probabilities: 0 sure, 1 undecided) open as result layers, ready for the
  validation (the uncertainty as a stratum, too). Before applying, the class
  map can be **post-processed** as Zeit does it: *Smooth the probabilities*
  (Bayesian smoothing, Camara et al. 2024, written from the paper; it agrees with
  bayesEO to about 2e-3: each class's probability pulled
  towards its neighbours', the more where they agree; window, smoothness and
  neighbours as in the paper) and a *Minimum mapping unit* (patches of fewer pixels
  merged into the neighbouring class of the longest border); the uncertainty
  stays the model's. When a SNIC segment-label layer exists for the series,
  pick it under *Segments (OBIA)* to aggregate probabilities per segment instead,
  choose the segment labeling method (`Mean`, `Median` or `Majority`), and
  optionally run *Segment Bayesian smoothing* (shrinking each pixel's class
  logits toward its segment's top fraction before labeling and computing segment
  entropy; *Minimum mapping unit* still runs afterwards if set). For a map you already have, Tools > Classification & pattern recognition >
  Post-processing (classes).
- **Area of applicability** (Meyer & Pebesma 2021, as Zeit's `aoa` and R's
  CAST): where the model can be trusted. A Random Forest, TempCNN or L-TAE
  model keeps its samples' series as it reads them (gaps filled, scaled; up to about
  a million values, as many of each class as their share) and the threshold of
  their dissimilarity: each sample's distance to the nearest sample of another
  place (another polygon or pin), over the mean distance between samples, and
  the threshold the upper whisker of those (75 % quantile + 1.5 IQR). Applied
  with *Area of applicability* ticked, it also gives the **dissimilarity
  index** of each pixel (its distance to the nearest sample over that mean)
  and the **AOA** (Byte: 1 inside, 0 outside, 255 not classified): outside it
  the class is an extrapolation the validation says nothing of. The tick's
  tooltip gives the model's samples and threshold; older models, Presto's and
  U-TAE's keep no samples. A forest's values are weighed by their importance
  (as CAST weighs a model's variables): a date that does not tell the classes
  apart does not make a pixel unlike the samples.
  - **Error profile** (CAST's `errorProfiles`, Zeit's `error_profile`): the
    validation samples (whole places held out from the training) sorted by
    their DI to the samples of the other places, the accuracy in moving
    windows of 5 of them, and a curve that only falls fitted to those (a
    monotone P-spline). The model keeps it; the Apply tab draws it, and an
    applied model gives the **expected accuracy** of each pixel inside the
    AOA (NaN outside), a continuous map of its uncertainty.
  - **Local point density** (ticked under *Area of applicability*; slower):
    how many training samples are as near a pixel as the threshold, i.e.
    whether the model learned from many samples like it or from one.
  - **Mahalanobis distance** (Classification window, Settings: *Area of
    applicability by the Mahalanobis distance*; CAST's `method = "MD"`): the
    samples whitened by their covariance, so values that move together
    count once. It needs values of full rank: a series' filled gaps are
    combinations of the dates around them, and then the Euclidean distance is
    kept (the task's log says why).
  - **Validation & uncertainty > Area of applicability (AOA)...** opens the
    Apply tab with *Only the area of applicability* ticked: the DI, the AOA,
    the LPD and the expected accuracy, mapped without classifying (the
    network is not run).
- **Active sampling (suggest points)**: once a classification (or AOA) has been
  run on the series, open *Active sampling (suggest points)* in the Apply section
  of the model panel, pick a *Criterion* (*High uncertainty*, *High dissimilarity
  (DI)* or *High confidence*), set the number of *Points*, minimum *Spacing
  (px)* and *Min score* (and optionally *Only outside AOA* when an AOA layer
  shares the window), and click *Drop suggested pins* to place spaced,
  deduplicated pins directly on the map ready for visual inspection, labeling
  and retraining.

**Presto** (Tseng et al. 2023) is pretrained by its authors on monthly series
of Sentinel-1, Sentinel-2, ERA5 and SRTM worldwide. Janus runs its encoder with
their weights (3 MB, downloaded once from their repository and checked against
their SHA-256; without network, put `default_model.pt` in a folder and set
`JANUS_WEIGHTS` to it): the series' bands are matched to Presto's inputs by
name (blue, green, red, rededge1-3, nir, nir08 or B8A, swir1, swir2, VV, VH,
elevation, slope, or the B02... names), their units found from the values
(reflectance 0-1 or x 10000; dB or linear backscatter), and a year of monthly
composites made (each month the median of its observations; *The series' own
dates* gives it up to 24 dates as they are), with each pixel's latitude and
longitude. Two uses:

- *Make the embeddings*: Presto's encoding of every pixel of the scope (128
  values) for the year, written as an embedding layer that opens in the
  Embeddings panel like TESSERA's and AlphaEarth's (principal components,
  similarity, change).
- *Train*: a classifier on the encodings (the encoder kept as pretrained, a
  linear head learning from your samples; Adam 1e-3, 50 epochs, as
  `zeit.ai.train`), applied as the others. Few samples suffice where the
  encodings separate the classes.

Janus's encodings are those of the authors' code to float32's precision (a few
millionths; `tools/presto_reference.py`, `crates/janus-ml/tests/presto.rs`).

**U-TAE** (Garnot & Landrieu 2021) segments whole patches (32, 64 or 128 px a
side, every date): a U-Net encodes each date, a temporal attention fuses them at
the bottleneck and weighs the dates of every scale, so a pixel's class comes
from its neighbourhood too (the edges of fields). It learns from dense labels:
every pixel of the polygons of the sources above (or of the pins and points:
one pixel each), or *A class map* (every pixel of a classification already on
the map, e.g. a TempCNN's corrected), optionally only *inside the ROI*. Each
band is standardized (its mean and deviation); a date without observation is
left out of the attention. With the ten Sentinel-2 bands (B2, B3, B4, B5, B6,
B7, B8, B8A, B11, B12, by name) it can *start from the authors' PASTIS
weights* (20 crop types in France; 13 MB taken once from their Zenodo record,
CC-BY-4.0), its last layer made for your classes. The image (or the visible
area, or the ROI) is classified in windows overlapping by a quarter, each pixel
the mean of the windows' probabilities. With the authors' weights, Janus's
U-TAE gives the scores of their code (zeit.ai.utae, a port of it layer for
layer) to float32's precision (`tools/utae_reference.py`,
`crates/janus-ml/tests/utae.rs`).

TempCNN (Pelletier et al. 2019) and L-TAE (Garnot & Landrieu 2020) are written
from their authors' papers and code, not from sits, and trained with the
authors' settings. On sits' own samples (`samples_modis_ndvi`,
`samples_l8_rondonia_2bands`), against sits with its defaults, the mean test
accuracy over three seeds is:

| samples | model | sits | Janus |
|---|---|---|---|
| MODIS NDVI | TempCNN | 0.870 | 0.877 |
| Rondonia Landsat 8 | TempCNN | 0.698 | 0.823 |
| MODIS NDVI | L-TAE | 0.873 | 0.888 |
| Rondonia Landsat 8 | L-TAE | 0.229 | 0.833 |

sits' L-TAE reaches 0.229 on the Rondonia samples, which suggests that sits'
own training failed there (a reading to take with caution: we ran it as a black
box). `tools/ml_sits_reference.R` runs sits; the comparison is
`crates/janus-ml/tests/sits.rs`. TempCNN and L-TAE models saved by earlier
versions of Janus no longer open ("model from an earlier version of Janus:
train it again"); Random Forest, U-TAE and Presto models open as before.

## Field delineation (parcels)

**Tools > Classification & pattern recognition > Field delineation (parcels)** draws the fields of a
Sentinel-2 series (blue, green, red and NIR, L2A digital numbers) as parcels,
with the networks of Fields of The World (Kerner et al. 2025) and WRI's Trazo
(Grupp et al. 2026): a U-Net (EfficientNet-B3) that labels each pixel of two
composites of a season, window A about the green-up and B about the harvest,
as background, field interior or field boundary. Ported to Burn from their
published weights (CC-BY-4.0, downloaded once into Janus's folder), on the GPU
or the CPU, no Python.

- **Model**: Trazo3 (South America, best in Mato Grosso), Trazo SA (the soy
  ecoregions), Trazo2, Trazo1, FTW B3 (the world), or a `.janusfields` file
  trained in Janus (*Open...*). The Trazo networks read the composites as they
  are (as they were trained: upsampled, their pixel IoU in Mato Grosso falls
  from 77 to 55 %), FTW's upsampled twice, as `ftw inference run` does.
- **Season**: found in the series (the area's NDVI date by date; each window
  *± days* about its start and end, shown by *Find the season*) or two windows
  chosen; each window's median composite, the quality band applied.
- **Parcels**: *watershed* (each field's sure interior, *Seeds* %, floods over
  the boundary's probability, so neighbouring fields touch) or *interiors
  (FTW)* (each set of connected interior pixels, as `ftw-tools polygonize`);
  a *Minimum area* (smaller ones merged into a neighbour) and a *Simplify*
  tolerance. *Tiles* of 128-512 px overlapping, each cut back to its middle.
- **Outputs**: the class map, the interior and boundary probabilities, the
  parcels' map and their polygons (`fields_parcels.gpkg`: `area_ha`,
  `perimeter_m`, `pixels`, `mean_interior`), opened as a vector layer.
- **Train on your fields**: a vector layer of fields drawn (or opened) in an
  area and an ROI around that area, where every field is drawn (in the ROI,
  pixels in no polygon are background and the polygons' edges boundary;
  outside it nothing is assumed). The chosen model is fine-tuned on chips of
  the ROI (its batch normalization frozen) for a number of epochs and saved in
  `field_models/NAME.janusfields`, chosen as the model at once.

On the Trazo dataset's test chips, scored as `ftw model test` scores them,
Trazo3 in Janus gives WRI's published figures (pixel IoU of the interior
79.1 % in Mato Grosso, 75.3 % on the soy set, 68.1 % in Chiquitania; WRI:
79.2, 75.0 and 68.8; `crates/janus-ml/examples/fields_eval.rs`), and its
scores are those of PyTorch's segmentation_models_pytorch within 1e-3
(`tools/fieldnet_reference.py`, `crates/janus-ml/tests/fieldnet.rs`). The
watershed finds more whole fields than the interiors (object recall 36, 49
and 44 % against 25, 35 and 36 %). The guide: `site/fields.html`.

## 3D cube and Terrain

**View → Analysis → Cube** draws the active series as a block: the map below
(east, north), time upward, the newest date on top. It is a way of reading a
series before analysing it; the guide is
[the 3D cube and Terrain](https://sacridini.github.io/janus/cube.html).

- **Camera**: left drag turns, middle drag or Shift + drag moves, the wheel
  zooms, a double click goes back to the isometric view; *Isometric*, *Top*,
  *South*, *East*, *Height* and *Own window*. Hovering names the pixel, date and
  value; a click goes to that voxel's date (the date's grip or outline can be
  dragged); a right click: go to the date, crop from there up or down, pin the
  pixel.
- **Views**: *Values* (the map's colours; no data is see-through), *Gaps* (only
  the missing values of the pixels that have one at some date), *Anomaly* (less
  the mean of the same calendar month over every year, or less the pixel's mean)
  and *Change* (less the value a year before, or at the date before). Beside the
  block, the scene's mean (or share missing) at each date; a click goes to the
  date.
- **Classes**: the legend hides classes (here and on the map) and the area by
  class at each date is beside the block. *Change* is *since* the date before or
  the first date, with *From*, *To*, the three commonest changes and *Hide the
  others*.
- **Parts**: the histogram's handles filter (*Hide the others*: see-through
  rather than dimmed; *Low*/*High* or *Falls*/*Rises*: the 2% at each end of a
  difference), *Cut at the date*, *Crop* (with *Fill*, *Whole*, *From ROI*,
  *To ROI* and *Full resolution*, which reads the cropped columns and rows from
  the files) and *Curtain* (a wall along the map's transect).
- **First time only**: of each pixel, the first date where the filter, the
  classes shown or the change holds, coloured by its date, *for N dates in a
  row* (1 for classes, 2 for numbers, unless changed).
- **Plates** (2 to 12 dates, on by default up to 8): each date apart from the
  others.
- **Summary** (on the block's corner): what the series is over the block's area
  and dates: dates, share of valid values, longest gap, season, a screening of
  the trend and suspect dates; for classes the share that changed, the changes
  undone at the next date and suspect dates. The blue parts open the view that
  shows them.
- A spectrum is a block of its bands by wavelength, without *Anomaly*,
  *Change*, *First time only* or *Summary*.
- The bands of one image (a stack) are plates too, the first on top, each in
  its own range, with *Values* and *Gaps* only: which bands have holes, stripes,
  clouds or edges the others do not, and which look alike. The Display panel's
  *Per-date range* colours a series the same way, each date in its own range.

**View → Analysis → Terrain** drapes the map's image (values, classes or
composite) on an elevation model: the *Copernicus DEM* (GLO-30, or GLO-90 where
the image's pixels are too large for it; downloaded only when asked for, and
kept) or a *File...* (metres, warped to the image). *Vertical exaggeration*
(*Auto*, *True* for to scale), *Shading*, the cube's camera, a right click to
pin. Beside it: the mean of the date shown by slope aspect and the R² with the
elevation, or, for classes, the commonest class in each fifth of the heights.

**Export** (beside *Own window*, in both tabs) writes the view as it is: a PNG,
or an animation (GIF; MP4 and WebM with ffmpeg) of the block turning, of the
dates one after another, or of both. Size (the screen's or a fixed one),
background (the map's or white), legend and title are chosen in its window.

## Spectra (hyperspectral)

A file whose bands carry their wavelength opens as a **spectrum** instead of a
series in time: the chart's axis is the wavelength (nm), the time bar moves
through the bands and each layer is labelled by its wavelength (*650.2 nm*).
It works for any such file; EnMAP, EMIT and Tanager were tested.

- **Wavelengths** are read from the band metadata (ENVI's `wavelength` and
  `wavelength units`, nm or µm), from GDAL's `CENTRAL_WAVELENGTH_UM`, or from
  the `METADATA.XML` of an EnMAP product (its GeoTIFF delivery has none of its
  own). Bands are sorted by wavelength.
- **EnMAP**: open the product folder, the folder its zip extracts to (the
  product in a subfolder) or its `…-SPECTRAL_IMAGE` file: the spectral image
  is opened alone, not the quality layers beside it. Example
  scenes (L2A, no registration):
  [enmap.org/data_tools/exampledata](https://enmap.org/data_tools/exampledata);
  the whole archive is free with a DLR account.
- **EMIT** (NASA): open the NetCDF file of the L2A reflectance or the L1B radiance
  as it is. Its cube is in the sensor's geometry; Janus puts each pixel in place by
  the file's own geometry lookup table (GLT), without writing anything to disk, and
  the bands at the water absorptions are no data. A granule shorter than it is wide
  (fewer lines than samples) opens by its variables instead.
- **Tanager** (Planet): open the *ortho* HDF5 file (`ortho_sr_hdf5`, or the radiance
  one). The bands marked as bad in the file are no data. It also opens by URL, but
  each pixel's spectrum then takes one request a band (half a minute the first
  time): download the file to work on it.
- The other variables of an EMIT or Tanager file (uncertainty, masks, elevation) are
  in the Display panel's list. Only Janus reads these two as they are: what needs a
  file on disk for other programs (the calculator's results, Copy Python, a virtual
  warp) asks for the bands to be exported to a GeoTIFF first.
- **On the map**: a spectrum opens in **true colour** (bands nearest to 640,
  550 and 470 nm) in the *RGB composite* mode; the composite list above the
  R, G, B sliders also has colour infrared, SWIR and agriculture. *Value* mode
  shows one band, the time bar choosing which (it starts at 860 nm).
- **On the chart**: the spectrum of the cursor, the pins and the ROI (mean and
  p10–p90 per band). Bands without data (e.g. the water absorption bands, all
  no-data in EnMAP L2A) leave a gap, and so does a stretch of the spectrum
  without bands (EnMAP L2A has none from ~1760 to ~1940 nm). Other spectra open
  as layers are drawn on the same axis and follow the band shown.
- **CSV** (copy the chart): a `wavelength_nm` column instead of `date`.
- **Index map** (Display panel → *Index map*): NDVI, NDRE (red edge), NDWI,
  NDMI, NBR, NDSI or PRI from the bands nearest to their wavelengths, added as
  a layer of its own above the spectrum (dated by the scene's name, e.g. an
  EnMAP product's acquisition date).
- **Principal components and similarity** (Display panel → *Principal
  components, similarity*, or the Embeddings panel): each pixel's spectrum is
  one vector, as embeddings are. *Principal components (RGB)*: the first three
  of the whole scene, or of an ROI (*ROI (local)*), as red, green and blue.
  *Similarity to a reference*: the cosine of the angle between each spectrum
  and the cursor's, a pin's or the ROI mean (1 = the same shape, brightness
  does not count; the spectral angle of SAM is its arc cosine). Bands without
  data anywhere are left out; the view can be exported as a GeoTIFF at full
  resolution (Ctrl+Shift+M).
- **A series of scenes** (one file per date, e.g. a folder holding several
  EnMAP products): dates from the names, each band named with its wavelength,
  and the *Index by wavelength* list in the Bands section. It opens in NDVI.
- **Every band in each block**: a compressed GeoTIFF with every band in each
  block (pixel-interleaved, `gdal_translate`'s default; a stack exported from
  Earth Engine) decompresses all its bands for any one of them. Janus reads it
  block by block, every date of a block at once, its blocks decompressed by
  Janus itself when DEFLATE or ZSTD without a predictor: the overview, an ROI
  and the exact series each decompress a block once (875 Float64 bands of
  1690 x 1675, a CCDC stack of 3.3 GB, 125 dates of 7 bands: the overview in
  5 s rather than over 15 minutes). Zoomed in, the first date shown at a
  place reads every date there at once (each block decompressed once) and
  keeps them in memory (an eighth of it at most, the places seen longest ago
  let go first): paging or playing through the dates there reads nothing
  more. The full-resolution cache of such a file is built block by block
  too, every date at once (the CCDC stack: 7 s rather than about two hours).
- Of the Zeit tools, **MNF** and **hyperspectral unmixing** run on a spectrum;
  the others work along time, or on the bands of a date of a series, and are
  disabled.
- **MNF** (Tools → Spectral analysis → MNF, Minimum Noise Fraction) turns the
  hundreds of noisy bands of a spectrum into components ordered by how much
  signal they have compared with noise: the first ones show the scene, the later
  ones are mostly noise. It can also rebuild every band from the first
  components only, which removes much of the noise; the result is one GeoTIFF
  with its wavelengths (`mnf_denoised.tif`), so it opens as a spectrum of its
  own. On a spectrum it writes 20 components unless you ask for another number
  (0: all). To see how many are worth keeping, look at `mnf_eigenvalues.csv` in
  the run's folder: a component whose SNR is near 0 is noise. Two cautions. The
  noise is estimated from the differences between neighbouring pixels, so an
  orthorectified product with repeated pixels (EMIT, through its GLT) shows an
  SNR somewhat too high, while the order of the components is hardly affected.
  Smooth fields left by processing (atmospheric correction, for instance)
  differ very little between neighbours and can come first, as blurred
  components before the ones with the scene's detail.
  Striping counts as noise or as signal depending on its direction: choose the
  direction of the differences (*Noise estimate*) to suit it.

## Embeddings

Foundation models summarise each 10 m pixel and year as a vector:
AlphaEarth Foundations (Google DeepMind; 64 dimensions, from
optical, radar, lidar and climate data) and [TESSERA](https://geotessera.org)
(128, from Sentinel-1 and -2 time series). The values have no physical unit;
what matters is how vectors compare: similar places have similar vectors.

**Opening.** A folder with one GeoTIFF per year and one band per dimension (what
Janus downloads, or `zeit.save_raster` per year), a single GeoTIFF of one year
with 16 or more bands, or `zeit.save_raster`'s file of every year (bands
`<date>_A00`...). Janus recognises them by Zeit's `ZEIT_EMBEDDING` tag or by
their band names (`A00`, `A01`...), and opens the **Embeddings** panel. Zeit's
change detection tools are disabled on them (an embedding has no seasonal
signal), as Zeit itself refuses them.

**Compact copies.** Janus also reads the int8 copies Zeit writes with
`zeit.save_raster(emb, path, compact=True)` (`--compact` in `zeit embeddings`),
a GeoTIFF or COG a quarter of the size, tagged `ZEIT_EMBEDDING_ENCODING`
(`aef-int8` for AlphaEarth, `scaled-int8` for TESSERA and the rest). They open
as the float32 file of the same cube: the same dates and dimension bands (the
`scaled-int8` file's per-date scale bands are not shown), and the map and the
Embeddings panel get Zeit's decoded float32 values, NaN where there is no
embedding; a folder of single-date files (a file a year) opens as a series. What
reads the files band by band (the calculator, Zeit's tools, Copy Python, zonal
statistics, warp) refuses them with a message to save float32 in Zeit. A file
with an encoding this Janus does not know is refused with a message to update
Janus. Janus writes them too: tick **Compact (int8)** in the download (below).

**Adding them over any series.** In the **Layers** panel, *Embeddings*: pick the
source, the years and the cell size (10 m native; coarser cells are the mean of
the 10 m vectors), the visible area or the ROI, and **Add embeddings**. The size
is estimated first (Int16, or Int8 when compact; D values per pixel and year) and very large areas are
refused. Janus downloads them itself, no Python needed, in the background (a bar on the map tells the year and
the time left; **Tools → Tasks** has its log) and writes one GeoTIFF per year
under `%LOCALAPPDATA%\Janus\results\embeddings`; the layer is added on top,
reprojected if the series is in another CRS, while the series you were studying
stays active. The first AlphaEarth download fetches its file index (78 MB, once
a month).
**Compact (int8)**, off by default, writes Zeit's compact copy of each year instead of Int16
(about half the size, the size shown is for it); the Embeddings views read it, the
calculator and the Zeit tools do not.

**Views** (Embeddings panel):

- *Principal components (RGB)*: three components (PC1-3 by default; any of the
  first six) stretched between the 2 and 98 % percentiles. One PCA for every
  year, so a colour means the same in each year and playing the series shows
  real change. *ROI (local)*: the PCA of the ROI's pixels only, applied to the
  whole map: the colours spread over the differences inside the ROI (e.g. the
  states of a forest that the whole scene's PCA spends on water vs. city). It
  is fitted again as you move the ROI (a few milliseconds).
- *Similarity to a reference*: the cosine similarity of every pixel to the
  vector under the cursor (live, as the mouse moves), a pin, or the ROI's mean
  vector, in the year shown or a fixed year. The panel charts the similarity of
  the cursor and the pins over the years ("did this pasture come to look like
  the forest?").
- *Change between years*: 1 − cosine similarity of each pixel's vectors in the
  year shown and the previous year (or a fixed year).
- *Band values*: one dimension as an ordinary band, with every mode of the
  Display panel.

The panel also plots the *latent profile*: the D values of the cursor's and the
pins' vectors. The status bar shows the components or the similarity under the
cursor.

**Saving a view** (File → Export embeddings as GeoTIFF...): the view shown, over
the visible area or the whole layer, as a Float32 GeoTIFF on the layer's own
grid and CRS (no data = NaN), computed again at full resolution from the
vectors in the files (not from the reduced copy on screen). *Principal
components*: one band per fitted component (six), the scores along each one
(not stretched), named with their share of the variance; *Similarity*: one band,
the cosine similarity to the reference shown; *Change*: one band, the cosine
distance between the two years. The model, year, reference and licence go in
the file's metadata.

**How it is computed.** Every year is kept in memory at reduced resolution as
Int8 with a scale per dimension (within the overview memory of Settings), its
range taken from a sample of every year (0.1 to 99.9 %, widened by 5 %): every
year fits it, not just one. The
PCA takes up to 65 536 vectors: the covariance in parallel with SIMD kernels
(AVX2 + FMA when the CPU has them, else SSE2; NEON on Apple Silicon), then the
leading eigenvectors by subspace iteration. Measured (2026-10-10, 18 threads,
AVX2): a PCA of 128 dimensions in ~10 ms (covariance 4 ms, 19 ms without SIMD),
an image of a year of 1 Mpx in ~4 ms; reading 8 years of TESSERA (622 × 453 px,
480 MB of GeoTIFFs) in ~4 s. `jn --selftest-embeddings` prints these timings on
any computer.

## Vector layers

Field plots, samples of a map's accuracy assessment, forest inventory plots,
parcels or burned areas usually come as vector files. File → **Add vector
layer...** (or the **Layers** panel, a drop, the Files panel, the command line)
reads them through OGR, which comes with GDAL: GeoJSON, Shapefile, GeoPackage
(each of its layers becomes a vector layer), KML/KMZ, FlatGeobuf, GML, GPX and
CSV tables of points (columns named `x`/`lon`/`longitude`/`easting` and
`y`/`lat`/`latitude`/`northing`; without a CRS, coordinates within ±180/±90 are
read as longitude and latitude).

- **On the map**: in the drawing order of the **Layers** panel, with the
  series (a new vector layer on top; drag it under a series, or right click →
  *Move*, and the series covers it), on every map panel and the swipe, in any
  CRS (placed on the active layer's grid through PROJ, in
  parallel and in the background, again whenever the active layer changes to
  another grid: the map goes on meanwhile, the layer marked *placing...* in the
  **Layers** panel). Points
  are dots; lines and polygons (with their holes) are outlines. Each layer has
  a colour, can be hidden or removed; right click its name for *Zoom to it*.
  A layer far from the series (a country of another continent, outside the
  series' CRS's area of use) is reached too: the map goes as far as every
  vector layer, by panning or by *Zoom to it*.
- **The map in a vector layer's CRS** (right click its name → *Use this
  layer's CRS for the map*), as a GIS's project CRS taken from a layer: a
  layer drawn on a series of a far CRS (Brazil on a European tile in
  EPSG:3035) is as bent as that projection makes it; in its own CRS it is not.
  The map then stands on an empty canvas of the layer's extent in its CRS; the
  series stay open, drawn reprojected, and the chart and *Pixel values* under
  the cursor still follow them. What works on the active series (pins, the
  ROI, the transect, the analysis and Zeit tools, Display, exports of its
  values, the layer's *Extract series*, *Rasterize*, *Zonal*, *Profiles* and
  *Interpret*) is off meanwhile, each saying why, with a way back. The status
  bar shows *Map CRS: layer (CRS)*; a click on it, *Back to the series' CRS*
  (the layer's menu or the top of **Layers**) or making a series active goes
  back, its pins, ROI and transect where they were. Not kept in the project.
- **Without a raster**: vector files opened alone make a map of their own (an
  empty canvas in their CRS over their extent, with the basemap under them; no
  pixel outline under the cursor and no pins there: it has no values);
  it goes when a series is opened. The **Time series** and **Statistics**
  panels are left out until then: they come with the first raster series
  (where they were, if nothing else was moved) and go with the last one.
- **Large layers**: the GPU draws them, as a GIS does. Once placed, a layer
  is uploaded once (in the background, a moment for millions of vertices) as
  levels of detail (each ring simplified with Douglas–Peucker, the tolerance
  doubling from 1/32 of a pixel) in pieces along a Morton curve; each frame
  draws the coarsest level within half a screen pixel of the exact outline,
  and only the pieces in view. The 5572 municipalities of Brazil (IBGE 2021,
  16.9 million vertices) draw in about 0.3 ms a frame, the whole country or
  zoomed in to the street, against 45 ms (and an incomplete map) on the CPU;
  read in 0.5 s, placed in 0.05 s (0.4 s reprojected to UTM), built for the
  GPU in 0.4–1.2 s, 230–380 MB of GPU memory. A level is kept when it has at
  most 60% of the points of the finer one kept (counted on a sample of the
  pieces first, so only those are made); a ring smaller than a level's
  tolerance is a dot in it. A file is read whole up to 100 million vertices
  (about 80 bytes each once drawn). A state's CAR, made up
  (`tools/bench_vector_draw.py`: 1.2 million polygons, 34 million vertices,
  `bench/vector-draw.json`), is read in 1.6 s, placed in 0.4 s, built for the
  GPU in 1.0–1.3 s (730 MB on the GPU, 2.8 GB of memory in all: the memory
  freed by reading, placing and building given back; 4.9 GB before) and drawn
  whole 3–4 s after it was opened; a frame takes 4–9 ms with the whole layer
  in view, 1 ms 8 times closer, 0.4 ms zoomed in, and 97% of its outlines (as
  GDAL rasterizes them) are lit zoomed out, where the CPU drew 56% of a file
  cut at 20 million vertices. Until a layer is uploaded the CPU draws it
  (300 000 vertices a frame), and always the feature under the cursor, the
  one interpreted and those picked in the attribute table. The feature under
  the cursor (and `Alt` + click) is found through a grid of the features'
  boxes: 38 µs among those 1.2 million polygons (0.7 ms before).
- **Labels** (the layer's menu → *Labels*): the values of a column (a
  field's name, a municipality, a CAR id...; picked in its *Column* submenu)
  written on the map, their size, colour and halo (an outline that keeps them legible over any image). A
  polygon's label at its point inside (the one Alt + click and the
  interpretation use), a line's at the middle of its length, a point's to its
  right. A polygon or a line is labelled only when its box on screen is at
  least twice the label's height; no two labels overlap: the larger features
  first (a polygon's box, a line's length), a label that would cover one
  already placed is left out, as are those of a layer under another's; at
  most 1500 a view. The column is read on a thread (OGR skipping the
  geometries and the other fields), the label points made once per placement
  in a grid of cells, each cell's features from the largest, so a view of a
  million polygons takes only those large enough. Kept in the project, copied
  with *Copy style* (a saved style too), drawn in the map's PNG and the
  animation (*Pins, ROI and vector layers*). `--labels FIELD[,SIZE]` labels
  every vector layer (screenshots).
- **Style by attribute** (the layer's menu → *Style...*): *Single* is the
  layer's colour as before; *Categorized* gives each distinct value of a
  column a colour of its own (numbers sorted as numbers, text as text; no
  value in grey; with many values the colours repeat, and the window lists
  the first 63); *Graduated* cuts a numeric column in 2 to 12 classes, by
  equal intervals or quantiles, with a colormap (a value that is not a number
  is *no value*; a value on a bound is in the class above it). The window
  lists the classes with their colour (a click picks another), value or range
  and number of features; the column is read on a thread when asked. The
  classes unfold under the layer's row in Layers (at most 12 lines), and are
  in the PNG's legend. A colour a tool sets feature by feature (the validation
  sample, the folds) is drawn instead of the style; the style's colours take
  the layer's colour's opacity. *Fill polygons* fills each polygon with its
  colour (the layer's, or its category's or class's) at an opacity of its
  own (40 % at first); lines and points are not filled. A hole is told by
  nesting (even-odd), whatever way its ring turns. Kept in the project, copied
  with *Copy style* (a saved style too) and undone.
- **Attributes**: a file opens with its geometries alone (OGR skips the
  fields: 200 000 polygons of 16 fields read in 0.23 s from a GeoPackage
  instead of 1.07 s, 0.68 s instead of 1.85 s from a Shapefile); the fields
  are read when asked. Hovering a point shows its fields (read for it alone);
  for lines and polygons hold `Alt`. The status bar names the feature under
  the cursor.
- **Attribute table** (right click → *Attribute table*, or View → Attribute
  table): the layer's rows in a panel next to the chart (below the map without
  a series), read from the file in the background the first time; a filter
  (a text in any field), a click on a column's header sorts by it (numbers as
  numbers; again: descending, then as read), a click on a row highlights its
  feature on the map, a double click zooms to it.
- **Select by expression** (the field at the top of the attribute table, or
  the palette's *Select by expression...*): a SQL-like condition on the fields
  selects the features where it holds, drawn in yellow on the map and tinted
  in the table. *Select* replaces the selection (`Enter` too), *Add* joins to
  it, *Clear* empties it; `Ctrl` + click on a row toggles that feature, a plain
  click still picks one. *Selected only* shows just those rows. A layer's menu
  (and the table) then offers *Zoom to selection*, *Export selected...*
  (GeoPackage, GeoJSON, Shapefile or CSV) and *Clear selection*. Syntax: fields
  by name (`"double quotes"` for spaces; `$fid` is the feature id), numbers,
  `'text'`, `NULL`, `TRUE`, `FALSE`; `= != <> < <= > >=`, `AND OR NOT` and
  parentheses, `+ - * /`, `LIKE` (case-sensitive) and `ILIKE` with `%` and
  `_`, `IN (a, b)`, `BETWEEN a AND b`, `IS [NOT] NULL`. An empty value is
  NULL and a comparison with it selects nothing (use `IS NULL`); a field is
  compared with a number as a number, with a text as text. For example
  `area > 10 and use = 'pasture'` or `kind IN ('b', 'c') or n is null`. A
  mistake is shown with its place and the selection stays as it was.
- **A feature's menu**: right click a feature on the map (a pin under the
  cursor is removed instead, as before) → *Show in attribute table* (the
  table opened on its layer, its row picked, scrolled to and highlighted on
  the map), *Zoom to feature*, and over a series *Use as ROI* (a polygon) or
  *Follow as transect* (a line), as `Alt` + click does.
- **A geometry pasted** (`Ctrl+V` with no text field in use, **Edit → Paste
  geometry...**, or the command palette): the text is read as WKT (any case,
  `Z`/`M` variants, `MULTI*`, `GEOMETRYCOLLECTION`, several geometries one a
  line or separated by `;`, EWKT's `SRID=32723;`), as GeoJSON (a geometry, a
  feature or a collection, with its properties; an old `crs` member is
  honoured) or as the table QGIS puts on the clipboard (`wkt_geom` and a
  column per field). The CRS is the one the text states; else longitude and
  latitude (WGS 84) when every coordinate fits ±180/±90; else the active
  layer's. The window shows it and lets it be changed (WGS 84, the active
  layer's, or an EPSG code), and *Swap x and y* takes text written as latitude,
  longitude (it says when swapping would land on the layer). Then:
  **Use as ROI** (polygons; several are united, so overlaps do not cancel),
  **Add as layer** (anything, saved as a GeoPackage in the `pasted` folder of
  Janus's data folder and opened as a vector layer, with or without a series),
  **Drop pins** (at most 50 points, those on the image) or **Use as transect**
  (one line). The map moves to the geometry if it is not wholly in view, and
  `Ctrl+Z` takes the ROI or the pins back. Any other text pasted only gives a
  notice.
- **A polygon as the ROI**: `Alt` + click it. Its holes are left out; the
  statistics, box plots, embeddings' local PCA and the scatter use the pixels
  whose centres are inside, on every layer.
- **The ROI's vertices edited** (`Shift+R`, View → *Edit ROI vertices*): the
  ROI's polygon (drawn, or taken from a layer with `Alt` + click: the file is
  not changed) adjusted before it is used. Drag a vertex; drag the dot in the
  middle of an edge to add a vertex there; right click a vertex, or `Delete`
  over it, to remove it. Every change is a step of Undo (`Ctrl+Z`).
- **The ROI saved** (View → *Save ROI as vector...*): a GeoPackage, GeoJSON
  or shapefile of one polygon in the active layer's CRS (fields `name`, `layer`, `pixels`),
  opened as a vector layer if asked; `Alt` + click on it gives back the same
  ROI, pixel for pixel. Read back by geopandas and burned by
  `rasterio.features.rasterize` on the grid, an outline of 600 vertices with a
  hole gives the same 5 146 615 pixels (`tools/bench_profiles_vs_rasterio.py`,
  `bench/profiles-vs-rasterio.json`).
- **Profiles of every line** (right click a line layer → *Profiles of every
  line...*): each line, or each part of a multi-line, sampled about a pixel
  apart as the transect samples it (n = its length in pixels, rounded up,
  plus one, evenly spaced; distances in metres), through every date or a range
  of them, the values the chart shows. A task (Tools → Tasks, with progress and
  cancel, on the processing threads) that reads only the windows of up to
  128 × 128 pixels around the samples, each once a date, and writes
  `profiles.csv` (a row per sample and date: `fid`, the fields chosen, `part`,
  `sample`, `distance_m`, `x`, `y`, `col`, `row`, `date`, `value`) and, if
  asked, `profiles_wide.csv` (a row per sample, a column per date). Against
  shapely (`line_interpolate_point`) and rasterio on 200 lines over 4096 ×
  4096 pixels and 12 dates (2 822 100 rows): the same pixels and the same
  values, float32 for float32, distances within 5 µm; 0.72 s with 3 threads
  against 3.6 s reading each date whole with numpy and 71 s with
  `src.sample`; the CSV written in 0.77 s against 9.9 s by pandas.
- **Extract series** (right click, or the *Extract series...* button under
  the layer): the series of every feature at full resolution, as the chart
  shows them (band or normalized difference, quality mask applied), for the
  active layer or every visible layer, written as CSV in the background
  (Exports window):
  - points: the value of the pixel under each; polygons: the mean of the
    pixels whose centres are inside, with their count (`pixels`); lines are
    left out; a feature off a layer has empty cells for it;
  - *a row per feature, a column per date* (`fid`, the file's fields, `lon`,
    `lat`, then the dates; with several layers the columns are `<layer>
    <date>`), or *a row per feature and date* (`layer`, `date`, `value`),
    easier to read in R or pandas.
- **Interpretation** (right click → *Interpret...*, or *Interpret...* under
  the layer; the **Interpretation** panel, next to Statistics): the features
  one by one, as TimeSync does with Landsat. The map goes to each one (zoomed
  in to at least the *zoom on each* setting; a polygon whole) and its series is
  on the chart: a point gets a pin, a polygon becomes the ROI.
  - `←` / `→` (or `N` / `Shift+N`, Page Down / Page Up): previous / next
    feature; `O` (or *next open* in the panel) goes to the next one without a
    label; the *Skip labelled* checkbox makes the arrows pass the labelled
    features; *Next after a label* moves on by itself. In a validation project
    *Mine to do* narrows the list to the points you have not labelled. The
    panel's cards (Point, Validation, Keys), keys and navigation follow
    Validation Viewer by Dr. Matthias Baumann (Humboldt-Universität zu Berlin).
    *Validation & uncertainty → Interpretation layout* arranges the window for
    it (done once by itself at the first interpretation of a run).
  - `1`–`9`: a label of the label set (Stable forest, Deforestation,
    Degradation, Regeneration, Agriculture, Pasture, Water, Cloud / no data,
    Other by default; edit it under *Label set*); `0` clears it.
  - `D`: the date of the change is the date on the map (go to it with `[` / `]`
    or a click on the chart; with no interpretation going, the arrows do it);
    `Shift+D` clears it. *Notes* for anything else.
  - `Q` / `W` / `E` (or `Shift+1` / `Shift+2` / `Shift+3`): the label's
    *confidence* (low, medium, high). `Shift+E` adds another *event* at the map's date (the label chosen under
    *Other events*, else the feature's label): a point degraded, then cleared,
    keeps both.
  - **Chips** (Validation & uncertainty → Chips, or *Chips* in the panel): the feature at
    every date of the active layer, a small window around it in the map's
    colours (or its RGB composite), the feature's pixel outlined; *one per
    year* keeps the date nearest the map's day of the year. Click a chip to
    show its date on the map, double click to make it the date of the change.
    The next features' chips are read ahead. `G` shows and hides the grid.
    The cube's cards have a band combination (Map, RGB, CIR, SWIR).
  - **High-resolution imagery** (top of the Chips panel; *Imagery settings*
    turns it off): one card a year from the Esri World Imagery Wayback archive
    (the latest image inside the *phenology months*, 150 m wide by default),
    with the point's pixel (yellow), its 3 x 3 subgrid, the neighbouring
    pixels (dashed) and the exact point (red dot). The WAYBACK badge marks the
    source, `+n` more images of the year; where Wayback has no tiles at the
    finest zoom (often in rural areas) the card is from a coarser zoom and its
    caption says so. `Ctrl` + wheel zooms every card, a drag pans them all; a
    click opens the **lightbox** with every image of the year (`←` / `→` the
    image, `↑` / `↓` the year, `Esc` closes). The *Cache* card shows the points
    read ahead (*Prefetch ±n*), *Offline (cache only)* sends no request to Esri
    and *Download all points* fetches every point of the layer in the
    background, so that the sample can be interpreted offline. The images are
    Esri's (attribution: Esri, Maxar, Earthstar Geographics, and the GIS User
    Community); their terms of use apply.
  - **One label per year** (*Response* in the panel, as Validation Viewer's):
    the Validation card has a bar of years, each with its class, confidence
    and *n/a*; `Tab` / `Shift+Tab` go to the next / previous year and the map to
    its date. A point is validated when every year has an answer. Export adds
    a row per point and year (CSV) or `v_class_<year>` / `v_conf_<year>`.
  - **Fraction cover** (the Validation card's *Label mode*, as Validation
    Viewer's): an n x n grid (2 to 10, 5 by default, kept in the project or the
    labels file) in the pixel, drawn over the chips, the Wayback cards and the
    lightbox, its painted cells filled in the class's colour. Pick the class
    (`1`–`9` or a click) and drag over the cells to paint them; right-drag or
    `X` (the cell under the cursor) erases; outside the pixel, or with `Shift`,
    a drag pans. The fractions belong to the year of the image painted over.
    The card shows the share and cells of each class of the year painted last,
    "k of n² cells labelled" and *Clear year*. A point is validated when some
    year has every cell painted (or a class label); with no class label its
    reference is the majority class of the latest year painted. Export adds
    `frac_<class>`, `frac_n`, `frac_labelled` and `frac_year` and a
    `<name>_fractions.csv` with a row per point and year (the validation report
    writes `<project>_fractions.csv` and `labels_fractions.gpkg`). Follows
    Validation Viewer by Dr. Matthias Baumann (Humboldt-Universität zu Berlin).
  - The labels are saved a second after each change (in Janus' data folder,
    by file and layer): starting the interpretation of the same file again
    resumes it at the first feature without a label.
  - *Export table...*: the file's features with their fields and three more,
    `label`, `change_date` and `notes`, as GeoPackage, GeoJSON or Shapefile
    (with the geometries) or CSV (with `lon`, `lat`).

## Validation: accuracy and area (Olofsson et al. 2014)

The **Validation & uncertainty** menu turns a map — a Zeit result (LandTrendr's year of
detection, CCDC's breaks, a TWDTW or SOM class map...), a categorical layer at
a date (MapBiomas), or any raster file — into a stratified random sample,
interpreted point by point, and estimates of the map's accuracy and of the
**error-adjusted area** of each class, with confidence intervals, following
the good practices of Olofsson et al. (2014). A step-by-step guide with
screenshots, from the strata to the report, is on the website:
[Validating a map, step by step](https://sacridini.github.io/janus/validation.html).

**Design** (Validation & uncertainty → New sampling design; the **Validation** panel):

- *Maps to stratify*: one map, whose classes are the strata, or several, whose
  agreement is (a stratum for each number of maps that call a pixel change:
  *change in 2 of 3 maps*...). Each map is read as **classes** (its values),
  **intervals** of its values (edges, e.g. `-1, -0.1, 1` for a magnitude) or
  **events** (a date of change: > 0 is change, no data and 0 are not; with
  periods, e.g. `2000, 2010, 2021`, a stratum per period). Tick the classes
  (or intervals) that are change.
- *Buffer*: the pixels without change within N pixels of a change become a
  stratum of their own: omission errors (change the map missed) hide there,
  and a few points in it make the area of change much more precise.
- *Limit*: every pixel, the pixels inside the ROI, or inside the polygons of a
  vector layer.
- **Compute the strata**: one pass over the map(s) at full resolution in the
  background (another map is read on the first one's grid); the strata raster
  opens as a layer, with each stratum's pixels, area (hectares; on the sphere
  for a geographic CRS) and weight.
- *Sample size*: from the standard error wanted for the overall accuracy
  (eq. 13, with the user's accuracy expected of each stratum), or given;
  *allocation* proportional, equal, Neyman or by hand, with a minimum per
  stratum (rare change needs 50–100 points). The panel shows the errors the
  design should give: the standard error of the overall and of each user's
  accuracy, and the interval of the area of change.
- **Draw the sample and create the project...**: a GeoPackage (the project)
  and its strata raster beside it. The same strata, sizes and seed draw the
  same points. Later, *Add points* draws more in a stratum (still a
  stratified random sample).

**The project** (a GeoPackage: open it in QGIS, keep it with the paper):
`samples` (the points at their pixels' centres, with the reference label of
each), `labels` (every interpreter's labels), `strata` and `project` (the
design, the maps assessed, the translations). Validation & uncertainty → Open project...
resumes the work.

**Interpretation**: the sample opens in the Interpretation panel (see
[Vector layers](#vector-layers)), the map going to each point, its pixel
outlined. **Blind** (on by default): the maps assessed and the strata are not
drawn and the points are coloured only by their state (yours, others',
disagreement, adjudicated), so the reference is not swayed by the maps.
Labels describe the ground, not the map: the class, the date of the change,
the confidence, other events, notes. They are written to the GeoPackage a
second after each change. *Mine to do* lists the points you have not
labelled; *Reveal the map after labelling* (while blind) lets the Point card
show the map's class once the point has your label.

**Accuracy** (updated with every label):

- *Reference labels → the map's classes*: how each label reads for this map
  (guessed from the names; for a map of events, loss and disturbance labels
  are change); "can't tell" and clouds are left out. A point is change when
  any of its events is; with periods, by the date of the first.
- The overall accuracy, the **error matrix** in points or in proportions of
  area (a click on a cell lists its points in the Interpretation panel: the
  errors one by one), each class's user's and producer's accuracy, and its
  mapped and **adjusted area ± the interval** (a chart of both).
- *As the labels came*: the overall accuracy or a class's area as points were
  labelled, with its interval: label until it is narrow enough.
- Maps of events: the agreement of the **dates** (within ± k years, the
  histogram of the differences) and the **area of change by year** with its
  interval, from the reference's dates.
- *Areas by the ... estimator*: **direct** (the sample alone, Olofsson et al.
  2014; Stehman 2014 when the strata are not the map's classes),
  **difference** (model-assisted: the mapped area plus the estimated net
  error, the share where the reference has the class minus where the map has
  it) or **ratio** (the mapped area times the estimated ratio of the two;
  needs points the map calls the class) (Stehman 2013; McRoberts et al. 2018).
  When the strata are the map's classes the three agree; when they are not
  (another map assessed with the sample, transitions, a buffer stratum) the
  model-assisted ones give narrower intervals where the map is good. The
  accuracies do not change with the estimator. The choice is kept in the
  project and used by the report and its Python.
- **Transitions between two dates**: two of the project's maps of classes
  (e.g. two dates of a categorical series): each pair of classes (*Forest ->
  Pasture*) is a class, its mapped area counted pixel by pixel inside the
  strata (in the background) and its reference read from each point's label
  and its dated events: the class at a date is the label, or the last event
  on or before it with one of the maps' classes (the dates are guessed from
  the maps' names, and can be typed). The table gives each transition's
  mapped and adjusted area ± its interval, user's and producer's accuracy
  (*only changes* hides the persistences); *Python...* gives the
  `zeit.transitions` code. The strata need not be the transitions: the
  points are weighed by the project's strata (Stehman 2014).

**Maps**: one sample assesses many maps. Add a Zeit result, a layer at a date
or a file (*Assess another map...*): each is read at the points and its areas
over the strata, and its labels translated; the estimators weigh the points by
the project's strata (Stehman 2014), so maps other than the one stratified are
assessed without bias. The table compares their overall accuracy, the user's
and producer's accuracy of change and the area of change.

**Interpreters**: your name is in Settings (by default your login). Each
interpreter can label a copy of the project (*Save a copy for an
interpreter...*); *Merge labels from a copy...* brings their labels back (by
point, the newer kept). The panel shows each pair's agreement and Cohen's
kappa; *Adjudicate...* goes through the disagreements, and the label given
settles each (the others' labels shown).

**Report**: *Export the report...* writes `report.html` (design, maps,
matrices, accuracies, areas with figures, interpreters, a methods paragraph
and the references; the transitions between two dates, when chosen, with
`transitions.csv`) and a CSV of every table. *Python...* gives the
`zeit.accuracy` (and `zeit.transitions`) code that computes the same estimates,
by the same estimator, from the project's files.

## Official alerts against a map of change

**Validation & uncertainty → Official alerts...** (the Validation panel's
*Alerts* tab) compares a run's map of change dates (a Zeit result of this
session that is a date: LandTrendr's year of detection, CCDC's, BFAST's or
SCCD's break dates, CODED's change dates...; lengths of time, such as
LandTrendr's duration, are left out), or a map of dates from disk (a single map
open as a layer, or *File...*), with the alerts the agencies publish. A map from
disk gives its dates in band 1 (0 or no data: no change) in one of four
encodings, chosen under *Its dates as* or **detected** from its largest value:
decimal years (2019.5; whole years, 2019, up to 3000), year and day of the year
(2019183), YYYYMMDD (20190702) or days since 1970-01-01. It is
not an accuracy assessment (the alerts are another map, with errors of their
own; see the sampling design above for that); it tells where and when the two
maps agree, and how late or early one is against the other.

**Sources**

| Source | What it is | How Janus reads it |
|---|---|---|
| **DETER** (INPE) | Polygons of deforestation and degradation seen in daily WFI/AWiFS images, dated (`view_date`) and classed (`classname`: DESMATAMENTO_CR, DEGRADACAO, CICATRIZ_DE_QUEIMADA, MINERACAO...) | TerraBrasilis' WFS (`https://terrabrasilis.dpi.inpe.br/geoserver/ows`): `deter-amz:deter_amz` (Amazon) or `deter-cerrado-nb:deter_cerrado` (Cerrado), the map's box and window fetched in a task (Tools → Tasks) into a GeoPackage of the cache and opened as a vector layer (as *Add web layer...* does) |
| Any vector layer | Dated polygons (a date field, a class field optional) | An open vector layer or a file |
| **GLAD-L** (UMD; Hansen et al. 2016) | Landsat, 30 m (0.00025°), a pair of files per year and 10° tile: `alertYY` (2 probable, 3 confirmed) and `alertDateYY` (the day of the year, 1 = 1 January) | UMD's public bucket, no key: `storage.googleapis.com/earthenginepartners-hansen/GLADalert/C2/current/` (2021 to now), read over the network (`/vsicurl/`) for the map's box only; or files |
| **GLAD-S2** (UMD's GLAD laboratory) | Sentinel-2, 10 m (0.0001°), Amazon basin: `alert` (1 loss in the most recent observation only, 2 low, 3 medium, 4 high confidence) and `alertDate` (days since 2018-12-31) | The same bucket's `S2alert/alert/` and `S2alert/alertDate/`, no key; or files |
| **RADD** (Wageningen; Reiche et al. 2021) | Sentinel-1, 10 m, the tropics: as GFW encodes it, one band `confidence * 10000 + days since 2014-12-31` (2 low, 3 high) | GFW's GeoTIFFs need a GFW API key: open them from disk. *Of the map's area* reads GFW's public map tiles instead (`tiles.globalforestwatch.org/wur_radd_alerts/latest/default/14/x/y.png`, zoom 14, about 10 m at the equator; at most 400 tiles) and decodes their colours: the day is `R * 255 + G`, the confidence `B / 100 - 1` (gfw-data-api's `date_conf_rgb_calc`). The export of Google Earth Engine (Alert 2/3, Date `yyDOY`) is not read |
| **Integrated alerts** (GFW) | GLAD-L, GLAD-S2 and RADD in one band: `confidence * 10000 + days since 2014-12-31` (2 low, 3 high, 4 highest: two or more systems) | As RADD (`gfw_integrated_alerts`; the confidence of a tile's pixel in its alpha, `A >> 2`: 1 low, 2 high, 4 highest) |

GLAD-L's files of the years the window covers are paired by name
(`alert21_*`, `alertDate21_*`); several tiles or years keep each pixel's
earliest alert. The hover text of each product says where its files are.

**Rules** (the same in `tools/bench_alerts_vs_python.py`):

- The grid is the map's. A polygon covers the pixels whose centres it holds
  (GDAL's rasterization, as `rasterio.features.rasterize`); where polygons
  overlap, the earliest alert holds the pixel. A raster of alerts is warped
  onto the grid by the nearest pixel, each pixel's centre projected exactly
  (`gdalwarp -et 0`: GDAL's default interpolation within 0.125 pixel depends
  on how the warp is read, and took the other neighbour at a few edges).
  Pixels outside the alerts' cover (a raster's tiles) are left out of
  everything.
- A map pixel changed when its date (decimal years; Janus's: the year plus
  the days since 1 January over the year's length, to the nearest day) is in
  the window; an alert pixel when its alert's date is. The window is *From*
  and *To* (by default all dates).
- **Areas**: of change in both, only in the map, only in the alerts (ha, a
  geographic CRS's pixels by their latitude); the share of the alerts' area
  the map detects, of the map's change the alerts confirm, Dice's coefficient.
- **Counts**: an alert (a polygon, or a raster's patch of 8-connected alert
  pixels: its date the earliest, its confidence the highest) is detected when
  one of its pixels changed in the map; a patch of the map's change
  (8-connected) is confirmed when one of its pixels is an alert's. Polygons too
  small to hold a pixel's centre are counted apart.
- **Lag**: the map's date minus the alert's, in days, at every pixel in both
  (positive: the map later). Median, mean, quantiles (5, 25, 75, 95%; numpy's
  linear), the share within 30, 90 and 365 days either way, and a histogram of
  bins of *Bin* days (30 by default). A map of whole years (LandTrendr's) is
  said: its lags count from 1 January.
- **By class**: DETER's classname, or the raster's confidence: alerts,
  detected, their area, the median lag.

**Layers and files**: the **agreement map** (1 both, 2 only the map, 3 only
the alerts; the *Agreement* colours) joins the Layers panel, and for rasters
the alerts' dates (decimal years, as the map) too; the run's folder is
`RESULTS/alerts/NAME_TIME`. *Export CSV...* writes `NAME_summary.csv`
(metric,value), `NAME_classes.csv`, `NAME_alerts.csv` (every alert: its id,
date, class, pixels and hectares, those the map changed, detected, its median
lag, a polygon's own area), `NAME_lags.csv` (the
histogram) and `NAME_agreement.tif`.

**Command line**: `--alerts SOURCE[,KEY=VALUE...]` compares once a map of
change dates is there (a run of this session: `--zeit NAME --zeit-run`; a
result opened with `--layer` is a layer, not a run's map): SOURCE is `deter-amz`, `deter-cerrado`, `wfs`/`oapif`
(`url=`, `layer=`, `date=`, `class=`, `name=`), `glad-l`, `glad-s2`, `radd` or
`integrated` (`files=CONF;DATE;...` or `download=1` for the map's area); keys
`map=` (part of the map's name), `from=`, `to=` (YYYY-MM-DD), `tab=0` (the
panel left closed). `--screenshot` waits for the comparison and its layers.

Compared with geopandas, rasterio, numpy and scipy (the same rules written
with them): `tools/bench_alerts_vs_python.py` (`conda run -n geo`), results in
`bench/alerts-vs-python.json`:

| Case | Grid | Alerts (detected) | Both / only map / only alerts (ha) | Median lag | Janus | Python | Same numbers |
|---|---|---|---|---|---|---|---|
| Synthetic polygons (20 000, two classes) | 3000 × 3000, 30 m | 18 093 (8 300) | 99 458 / 76 475 / 348 575 | 200 d | 0.54 s | 1.84 s | yes |
| Synthetic GLAD-S2 (10 m over a third) | 3000 × 3000, 30 m | 2 242 (661) | 3 978 / 14 620 / 15 106 | 23 d | 0.30 s | 1.27 s | yes |
| DETER (Amazon), WFS | 831 × 667, 20 m | 91 (85) | 783 / 908 / 7 212 | 272 d | 0.03 s | 0.11 s | yes |
| GLAD-S2, UMD's files | 831 × 667, 20 m | 3 024 (284) | 654 / 1 038 / 4 870 | 145 d | 0.21 s | 0.28 s | yes |
| GLAD-L 2021-2023, UMD's files | 831 × 667, 20 m | 518 (143) | 333 / 1 359 / 1 053 | 116 d | 0.57 s | 0.66 s | yes |
| RADD, GFW's tiles | 831 × 667, 20 m | 2 049 (312) | 431 / 1 261 / 1 916 | −202 d | 0.14 s | 0.20 s | yes |

The real cases are the validation guide's place (16 × 13 km south-west of Novo
Progresso, Pará; `tools/make_tutorial_data.py`): LandTrendr's year of
detection on the NBR of the eight dry-season Sentinel-2 composites
(2017-2024) against the alerts of 2019-2023. Times are the comparison alone,
the median of 3 (the alerts already fetched: DETER's 98 features took 5.6 s,
RADD's 48 tiles 41 s); the rasters' times are mostly GDAL's warp, the same on
both sides. GFW's RADD tiles decoded by Janus and by Python from the same PNGs
give the same values. The lags count from 1 January of LandTrendr's whole
years, so their sign says little here; with a dated map (CCDC, BFAST) they
are the delay in days.

## Animation (GIF, MP4, WebM)

File → **Export animation** (`Ctrl+Shift+A`) writes the map over a range of
dates as a timelapse, drawn exactly as the map shows it (layers, colours,
detail tiles, basemap, results on top):

- **Dates**: from / to (a range that ends before it starts plays backwards; on
  a spectrum, bands), a step (every n-th date) and the frame rate (the map's
  speed by default).
- **Resolution**: 1× or 2× the map's size on screen (rendered at it, not enlarged).
- **Format**: GIF (no extra software; up to 256 colours per frame, optional
  dithering), MP4 (H.264) or WebM (VP9) through [ffmpeg](https://ffmpeg.org).
  Janus uses the ffmpeg set in File → Settings → Video export, else one next to
  the program, else the one on PATH (`winget install ffmpeg`, `apt install
  ffmpeg`, `brew install ffmpeg`). Without it, MP4 and WebM are disabled.
- **Overlays**: a large date stamp (top left, with the layer and display mode),
  the legend, a **scale bar** (ground distance at the centre of the view; needs
  a CRS; also available for PNG figures), pins, the ROI and the vector layers;
  the basemap's credit whenever it is shown.

While the frames are drawn a progress window keeps the view as it is (Cancel
stops it); each frame waits for its date, its detail tiles and the basemap's.
The date shown comes back at the end. Encoding continues in the Exports window
(`Ctrl+J`); a cancelled or failed export leaves no file behind. If ffmpeg fails,
the error shows its last lines (the full log is `ffmpeg.log` in Janus' data
folder). The frames can carry the coordinate grid, the north arrow and a title
too (the same choices as the PNG figure's).

## Figures

For a paper, the charts leave Janus as figures, not only as CSV. **Save
figure...** (the series chart's toolbar, and the button after the tabs of
Analysis: Seasonal, Cycles, Bands, Classes (the view shown: the shares, the
Sankey flows or the transitions), Scatter, Areas and Zonal; and the Transect
panel's) opens one small window, whose first choice is the **look**:

- **As on screen** (the default): the panel exactly as you see it, drawn by the
  same renderer as the interface (the GPU, through egui_wgpu), with the
  interface's theme (dark or light), fonts and text sizes, and the size the
  panel has on screen in points, with the same legend and hidden series. The
  panel's controls are left out (the plot keeps the size it has on screen).
  **Scale** 1x to 4x gives more pixels, not another layout (at 1x the PNG is the
  screenshot of the panel); the chart can keep or leave out the current date's
  line; the background is the panel's or transparent. **SVG** has the same
  shapes, with the interface's colours. **Copy image** uses the same picture.
- **Publication (size in mm)**: a figure for a paper, as follows.

In the publication look:

- **Size**: one column (85 mm), two columns (180 mm) or free, and the height in
  mm; the **font** in points (the figure's own, 8 pt by default); **white** or
  **transparent** background.
- **Format**: **PNG** at 150, 300 or 600 dpi (the dpi is written in the file),
  or **SVG**, in which the text stays text (editable in Inkscape or
  Illustrator), the lines and areas are paths, and an image (the Scatter's
  density, the spectrogram of Cycles, the transect) is embedded.
- The colours are those of a light figure whatever the interface's theme (a
  dark chart does not suit a paper), and what is only of the moment (the date's
  line and tag, the inspector's card, the panel's controls) is left out.
- **Save to** works as the exports' (a path, a name alone for the last export
  folder, **Browse...**, a warning before it replaces a file); the file is
  written in the background (File → Exports). **Copy image** puts the PNG on the
  clipboard.

The map has no figure of its own: File → Export map as PNG... adds the
coordinate grid, the north arrow and the title (see Export above); the layout
(several panels, an inset) stays for QGIS.

## Performance

- The first open of a cube builds a reduced overview of every date (in parallel
  on SSDs) and caches it in `%LOCALAPPDATA%\Janus\cache` (macOS: `~/Library/Caches/Janus`); later opens read that one
  file. Each date is saved as soon as it is built, so closing Janus in the
  middle of a build loses nothing: the next open reads those dates from the cache
  and builds only the missing ones. The **Performance** panel shows startup,
  build and read timings.
- Spinning HDDs are detected and read with a single sequential reader (two
  readers were measured to be 4× slower). While the overview builds on an HDD,
  pins, ROI and detail tiles wait, so the head is not pulled away.
- On an HDD the first open is bound by how fast the disk can sweep the files:
  GeoTIFFs stored as 1-row strips must be read almost entirely, even for a
  reduced overview. Cloud-optimized GeoTIFFs (tiled, with internal overviews) or
  an SSD make the first open much faster.
- On an SSD the first date of a new overview is read by every background
  reader together, rows split among them, and shown as soon as it is read; the
  other dates follow, several at once. 41 Landsat dates (7318×7329 Float32, LZW,
  1-row strips): the first image after 0.15 s on an NVMe SSD and 0.36 s on a
  SATA SSD (2.3 s when each reader took a date of its own), the whole overview
  in 3.6 s and 14 s.
- **Full-resolution cache** (`.janusfull` files next to the overview cache):
  every date in 64×64 blocks, each compressed losslessly (float bits as
  integers, difference with the previous pixel, byte planes, zstd), so a series
  reads one small block per date. Values are bit-for-bit those of the files
  (after nodata, scale, normalized difference and quality mask). Measured on
  Landsat NDVI composites on a 5400 rpm HDD (41 dates of 7441×7317 Float32, LZW,
  1-row strips, 8.5 GB per tile):

  | | from the files (HDD) | from the cache |
  |---|---|---|
  | exact series (41 dates) | 250–500 ms cold, ~5 ms once read | 0.7–1.0 ms |
  | ROI 256×256 (41 dates) | ~2 s cold, ~1.3 s once read | ~21 ms |

  Size: 6.3–6.7 GB per tile (1.37–1.41× smaller than raw floats; zstd alone
  gives 1.17×). On an HDD the first open builds it in the same read as the
  overview: the overview pass reads each date at full resolution, one thread
  streams the file ahead while four decode and compress, and the overview is
  taken from those rows; once a date is read the disk goes on to the next one
  while its last rows are decoded. 41 dates of 7318×7329 (7.7 GB) on a 4 TB
  HDD: both caches in 51–52 s, against 47 s to read the files alone. When the overview already came from its cache, the cache is
  built in a pass of its own (54 s per tile, bound by the disk). Each date is saved as it is
  built and used right away; a stopped build resumes.
- The cache is on by default for series on an HDD; **File → Settings**
  turns it on for every series or leaves it to **Build it now** (per series).
  With the files on an SSD it matters less.
- **Disk cache budget**: the overview and full-resolution caches share one
  budget, taken from the disk that holds the cache folder. Automatic (the
  default): a tenth of the disk, 8 to 256 GB (a 256 GB SSD: ~25 GB; a 4 TB
  disk: 256 GB); **File → Settings** sets one by hand instead. Either way a
  tenth of the disk (10 to 100 GB) is left free: as the disk fills up the
  budget shrinks and the least recently opened series leave the cache first;
  the open series' caches are never removed. Checked at startup, before each
  cache file is written, when a series is closed and every minute. A
  full-resolution build that does not fit is not started (the panel says why:
  the budget, or the disk's free space); one running when the disk fills up
  stops (**Resume** once there is room); an overview that does not fit is
  built in memory without being saved. The Performance panel shows what the
  caches take, the budget and the disk's free space. Basemap tiles keep their
  own limit (512 MB, `cache\basemap`).
- **Threads**: on an SSD the background readers (overview, full-resolution
  cache) use the processing threads of [Settings](#settings), at most 12, and
  exact series, ROI, tiles and the transect up to 4. On an HDD both are one
  reader whatever the setting (a disk decision); the full-resolution cache
  built with the overview decodes on half the processing threads (1 to 4).
  The Performance panel shows the counts in use.

## Updates

**Help → Check for updates...** asks GitHub for the latest release and shows the
version you use (also under **Help → About Janus**, with GDAL's), the new one and
its notes. On Windows, when Janus was installed with its installer,
**Download and install** downloads the new installer and **Install now** closes
Janus, installs the new version in the same folder (for you or for all users, as
before) and opens it again. Elsewhere, or from a build, **Download** opens the
new package in the browser. Janus checks once when it starts (Settings: *Check
for updates when Janus starts*); when there is a newer version, a notice says so
and the right of the menu bar shows *Janus X.Y.Z is out (you are using ...)* and
**Update**, which in the installed program downloads it at once (then **Install
now**).

### Crash reports

When Janus stops on a bug, it leaves a report for the next start. A panic writes
`crashes/crash-<date>-<time>.txt` in Janus's data folder (`%LOCALAPPDATA%\Janus` on
Windows, `~/Library/Application Support/Janus` on macOS, `$XDG_DATA_HOME/janus` on
Linux; `JANUS_DATA_DIR` names another): the versions of Janus, Zeit and GDAL, the
system, the GPU and its backend, the processing threads, the thread, the message, the
backtrace and the last 200 lines of the log. On Windows a native failure (GDAL, a
driver, an invalid access) also writes a minidump, `crash-<date>-<time>.dmp`, and a
short text with the exception code and the module it happened in. On Linux and macOS
a native failure leaves no report of its own, but Janus notices that the last run did
not close normally (it keeps a `running-<pid>.json` while a window is open and removes
it on a normal close).

The next time Janus opens, **Janus closed unexpectedly** shows the report. **Restore
the session** opens the layers of the last automatic save (when there is one), **Open
folder** shows the reports, **Copy report** puts the text on the clipboard, **Open an
issue** opens the new-issue page of GitHub in the browser with the report filled in
(cut to what a link carries; the whole file is in the folder) and **Dismiss** closes the
notice. Nothing is sent by Janus itself: read the report first, because file paths in it
may hold the names of people. Reports older than 30 days are deleted at the start.

## Settings

**File → Settings...** (`Ctrl+,`; Mac: `Command+,`). Everything applies at
once and is kept in the layout file, next to the other data of Janus
(`%LOCALAPPDATA%\Janus\layout-0.7.ini` on Windows).

| Setting | What it does |
|---|---|
| Interface | **Modern** (the default): the look of the image editors (Photoshop, Lightroom): the panels as rounded cards on a darker ground, their tabs on a darker bar, rounded controls, the selection in blue, soft shadows under windows and menus, and a proportional font (Inter); its themes are Photoshop's four greys, **Darkest** (the default), **Dark**, **Medium** and **Light**, picked from their swatches. **Classic**: Dear ImGui's look, as the C++ version draws it (its pixel font and the seven themes below). Everything else (the panels, their places, the menus, the shortcuts) is the same in both; `--interface modern|classic[,THEME]` chooses for one run |
| Coordinates | The format of the status bar's coordinates: *Auto* (the layer's CRS and longitude and latitude, as before), *Decimal*, *DMS* (degrees, minutes, seconds), *UTM* or *MGRS*; also by a right click on them, with *Copy* of the last point |
| Theme (classic) | **Dark** (the default), **Light**, **Classic** (ImGui's original colours), **Janus** (the program's colours: blue on navy panels, orange accents), **Studio** (mid grey with dark text and dark chart displays) **Graphite** (dark grey with a yellow accent) or **Matrix** (phosphor green on black). Status text and chart series are adjusted to stay legible on each; the map, its colour bars and exported figures keep their colours |
| Panels' background | How opaque the panels' backgrounds are, 10 to 100% (100% by default): below 100% the desktop (or whatever is behind the window) shows through the panels, the menus and the map's empty area, while text, chart lines, controls and the map's data stay opaque; in every window, the detached panels' included. Contrast is kept on the theme's own colours |
| Whole window | The opacity of the whole window, 20 to 100% (the system's window transparency: text and map included), and of every detached panel |
| Font size | Size of the interface text, 10 to 28 px (13 by default: ImGui's pixel font in the classic interface, other sizes its scalable font; Inter in the modern one). Widths grow with the font (the fields, lists, buttons and sliders, in proportion to 13 px), texts that would not fit are cut short with an ellipsis (the whole on hover); exported figures keep their text as at 13 px |
| Files panel follows what is opened | On by default: opening a series, a file or a folder (from anywhere) expands the Files panel down to it and scrolls there; its folder is listed again, so new files show up |
| Reopen the last session at start | Off by default. On: Janus opens with the layers, styles and view it had when it was closed (kept every minute and at exit, see *Projects* in [Using the window](#using-the-window)); a session with changes not saved in its project is marked changed (`*`) |
| Check for updates when Janus starts | On by default: one request to GitHub when Janus opens; when there is a newer version, a notice and, on the right of the menu bar, the version and **Update** (downloads and installs it; **Help → Check for updates...** shows its progress) |
| Processing threads | How many CPU threads Janus and Zeit may use, shown as *N of M* logical cores; default: all but 2 (at least 1), so the computer stays responsive during long runs. Applies to the readers of the open series (they shrink or grow at once), the full-resolution cache, exports (GeoTIFF compression, PNG) and Zeit: raster jobs started from then on (as `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS`, the BLAS limits and Zeit's `n_jobs`; jobs already running keep theirs) and the process that fits the chart and estimates run times (replaced in the background once idle) |
| Downloads at once | How many downloads (STAC series and composites, embeddings) transfer at the same time, 1 to 8 (default 2); the others wait their turn in Tools → Tasks |
| Overview memory | Memory for the overviews (1024 MB by default), shared by every layer open by their dates: 41 maps of one date each opened as layers of their own take what one series of their 41 dates takes. A single date has no statistics over time (nothing reserved for them). **Apply** reopens the active layer. `--budget` overrides it for one run |
| Disk cache budget | **Automatic** (the default: a tenth of the disk holding the cache folder, 8 to 256 GB) or a size set by hand, 8 to 2048 GB; shows the size now, why it is smaller when the disk is filling up, and what the overviews and full-resolution caches take (see [Performance](#performance)). From an older version, a full-resolution cache budget changed by hand is kept; the old default (64 GB) becomes automatic |
| Clear overview cache | Deletes the cached overviews except the open series' |
| Full-resolution cache | When it is built (on demand, series on an HDD, every series), and clearing it (see [Performance](#performance)) |
| Interpreter | The name your labels of a validation project are kept under (by default your login), see [Validation](#validation-accuracy-and-area-olofsson-et-al-2014) |
| Video export (ffmpeg) | The `ffmpeg` executable used for MP4 and WebM animations (**Browse...**); empty: one next to Janus, else the one on PATH (see [Animation](#animation-gif-mp4-webm)) |
