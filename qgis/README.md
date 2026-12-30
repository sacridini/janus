# Janus in QGIS

A Processing provider: Janus's time series tools in QGIS's toolbox, model designer, batch runs and Python, computed by
the Janus installed on the computer, in another process (`janus tools --json` and `janus run job.json`,
`docs/usage.md`). QGIS 3.34 to 4.x. Every tool of the catalogue that makes maps (48; `smooth` works on one pixel only) and Janus's own 23 operations:
downloads, data preparation, the raster calculator, the classifiers, vectors and tables, the tuning of a change tool.

- `janus_qgis/`: the plugin that goes into a QGIS profile. A thin loader: it finds Janus and loads the tools that come
  with it (a `qgis/` folder beside the program), so they are always those of the version installed. Plugins > Janus has
  "Settings..." (CPU cores by default, the program to use) and "Check installation...".
- "Open in Janus" and "Open as a time series in Janus" (`provider/janus_processing/open_in.py`): the layers selected
  shown in Janus's own window by `janus open request.json`, from Plugins > Janus and a layer's right-click menu.
- `provider/janus_processing/`: the tools, to be shipped with Janus. The forms are made from the catalogue Janus gives,
  kept in the profile (`janus/catalog.json`) until the program changes.
- `tests/run.py`: the tests, run by QGIS's own Python, in a profile of their own:

      "C:\Program Files\QGIS 3.34.14\bin\python-qgis-ltr.bat" qgis\tests\run.py

  They use `target/release/janus`; `JANUS_EXE` names another one. Class names run only those (`TestRuns TestStyle`);
  `JANUS_TEST_THREADS` holds each run of Janus (2). The classes are independent: at most 3 parts side by side.
- `tests/answers.py` and `tests/answers_operations.py`: every tool and every operation on data whose answer is known (a
  loss planted in a year, a shift in pixels, numpy's or GDAL's own result). `TestDownloads` needs the internet.
- `../tools/qgis_shots.py`: the guides' real examples (`tools/qgis_cases.json`) run in QGIS's own window, off the screen,
  checked against the values published in the guides and photographed for the site.

The CI (`qgis-test` of `.github/workflows/build.yml`) runs the tests on Linux in QGIS 3.34, 3.40, 3.44 and 4.4 with the
packaged Janus, all but `TestDownloads`.

## Inputs

The forms are made from each tool's descriptor (`params.py`):

- A series: layers or files, or a folder; for files of several bands a band or an index; a quality band. A tool that
  reads roles (blue, nir...) or every band has no band or index. Hyperspectral unmixing takes one image.
- `agreement` takes two or more maps; `level2` a folder of Level 1C products.
- The other series (ImproPhe's coarse one, the lagged correlation's driver, co-registration's reference layer) is a
  second pair of layers or folder, asked only in the modes that need it. Janus reads every band of it, so it has no
  band or index of its own.
- Places with a class (TWDTW, unmixing; the names of SOM's and k-means' clusters) are a layer of points or polygons
  and its class field. They are written to a GeoPackage for the run, so memory layers, filters and "selected features
  only" work.
- The map's date (MNF, CCDC's synthetic image, unmixing's endmembers) and the dates of CVA, iMAD and the radiometric
  normalization are date fields: Janus takes the series' nearest date.
- A list of several options is a list of boxes to tick.

The operations' forms are made from their descriptors alone (`operations.py`): every input is a parameter of the
descriptor. The calculator's layers are `a`, `b`, `c` and `d`, each an image or a series. A vector layer is copied, with
the fields asked for, to a GeoPackage of the run. A parameter that counts only with another's value (`when`) says so in
its help and is left out of the job otherwise.

## Outputs

A tool with a fixed list of maps has a destination each (a series in one GeoTIFF has a band per date); the first three
are made unless said otherwise. A switch of the tool that only turns outputs on (NDFI's fractions, SNIC's polygons...)
is not shown: asking for the output turns it on.

The tools with one map per metric, band or mode, or that write a file per date (temporal metrics, unmixing,
co-registration, topographic correction, MNF, level2...), have one "Folder of the results". Janus writes in it
directly (its VRTs hold full paths): a folder that has files gets a new subfolder, nothing in it is overwritten, and
a failed or cancelled run removes only what it made. "Open the results in QGIS" adds the maps as layers (at most 12;
of a series of more than 6 files, the first and the last) when the toolbox, batch or `runAndLoadResults` load
results.

An operation's outputs: a raster or a vector layer; a table (CSV, opened as a layer); a model (`.janusmodel`); a series,
as a folder with a file per date. *Save series as* takes the format from the file's extension (`.tif`, `.nc`, `.zarr`),
*Reproject* writes a virtual raster to a `.vrt`. The run's numbers (dates read, a classifier's accuracy, areas) are in
the log.

## Installing

The packages (`tools/package.py`) carry `provider/janus_processing/` as `qgis/janus_processing/`: beside the program,
on macOS in the application's `Resources/`. The loader is built into the program
(`crates/janus-app/src/qgis_plugin.rs`), which puts it into every profile of QGIS 3 and 4 and writes its own path in
the loader's `program.txt`: `jn qgis install` (`jn qgis`: what is there; `jn qgis remove`), Help > QGIS plugin... in
Janus, or the option of the Windows installer. QGIS's settings are left alone: the plugin is ticked once in its plugin
manager. `JANUS_QGIS_PROFILES` names another folder with `QGIS3/` and `QGIS4/` (for tests).

For development: `JANUS_QGIS_TOOLS` set to `qgis/provider` before QGIS starts, or `provider/janus_processing/` copied
to `target/release/qgis/`, and `target/release/jn qgis install`.

`MIN_JANUS` in `catalog.py`: the first Janus with `janus tools`.
