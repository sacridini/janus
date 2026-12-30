# Janus in QGIS

A Processing provider: Janus's time series tools in QGIS's toolbox, model designer, batch runs and Python, computed by
the Janus installed on the computer, in another process (`janus tools --json` and `janus run job.json`,
`docs/usage.md`). QGIS 3.34 to 4.x. A pilot: LandTrendr, CCDC and phenology (`PILOT` in `provider.py`).

- `janus_qgis/`: the plugin that goes into a QGIS profile. A thin loader: it finds Janus and loads the tools that come
  with it (a `qgis/` folder beside the program), so they are always those of the version installed. Plugins > Janus has
  "Settings..." (CPU cores by default, the program to use) and "Check installation...".
- `provider/janus_processing/`: the tools, to be shipped with Janus. The forms are made from the catalogue Janus gives,
  kept in the profile (`janus/catalog.json`) until the program changes.
- `tests/run.py`: the tests, run by QGIS's own Python, in a profile of their own:

      "C:\Program Files\QGIS 3.34.14\bin\python-qgis-ltr.bat" qgis\tests\run.py

  They use `target/release/janus`; `JANUS_EXE` names another one. Class names run only those (`TestRuns TestStyle`);
  `JANUS_TEST_THREADS` holds each run of Janus (2).

Not yet: the installers do not ship `qgis/` nor put the plugin into QGIS's profiles. To try it by hand, copy
`janus_qgis/` into the profile's `python/plugins/` and set `JANUS_QGIS_TOOLS` to `qgis/provider` before QGIS starts.
`MIN_JANUS` in `catalog.py` changes at the release that ships `janus tools`.
