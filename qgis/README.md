# Janus in QGIS

A Processing provider: Janus's time series tools in QGIS's toolbox, model designer, batch runs and Python, computed by
the Janus installed on the computer, in another process (`janus tools --json` and `janus run job.json`,
`docs/usage.md`). QGIS 3.34 to 4.x. Every tool of the catalogue that makes maps (48; `smooth` works on one pixel only).

- `janus_qgis/`: the plugin that goes into a QGIS profile. A thin loader: it finds Janus and loads the tools that come
  with it (a `qgis/` folder beside the program), so they are always those of the version installed. Plugins > Janus has
  "Settings..." (CPU cores by default, the program to use) and "Check installation...".
- `provider/janus_processing/`: the tools, to be shipped with Janus. The forms are made from the catalogue Janus gives,
  kept in the profile (`janus/catalog.json`) until the program changes.
- `tests/run.py`: the tests, run by QGIS's own Python, in a profile of their own:

      "C:\Program Files\QGIS 3.34.14\bin\python-qgis-ltr.bat" qgis\tests\run.py

  They use `target/release/janus`; `JANUS_EXE` names another one. Class names run only those (`TestRuns TestStyle`);
  `JANUS_TEST_THREADS` holds each run of Janus (2). The classes are independent: at most 3 parts side by side.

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
- The map's date (MNF, CCDC's synthetic image, unmixing's endmembers) is a date field.
- A list of several options is a list of boxes to tick.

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

Not yet: the installers do not ship `qgis/` nor put the plugin into QGIS's profiles. To try it by hand, copy
`janus_qgis/` into the profile's `python/plugins/` and set `JANUS_QGIS_TOOLS` to `qgis/provider` before QGIS starts.
`MIN_JANUS` in `catalog.py` changes at the release that ships `janus tools`.
