# SPDX-License-Identifier: GPL-3.0-or-later
"""The pictures of the "In QGIS" tabs of the site's tutorials, taken from QGIS itself with Janus's plugin.

    python tools/qgis_shots.py landtrendr ccdc ...      (no name: every case of tools/qgis_cases.json)

QGIS runs off screen, in English, with a profile of its own (target/qgis-shots), so nothing opens on the desktop and
the user's QGIS is left as it is. For each case: the inputs are opened as layers, the tool's window is filled in and
photographed (<out>/<case>-tool.png), the tool runs, and QGIS is photographed with the maps (<out>/<case>-map.png);
<out>/<case>.json says what the run gave. A case's "expect" are values the tutorials publish for a pixel: another value
is a failure, so the pictures are also a test on real data. Pictures go to target/qgis-shots/out: --site also writes them as the JPEGs of
site/assets/img/qgis.

Environment: JANUS_EXE (default: target/release/janus.exe), QGIS_BIN (qgis-ltr.bat or qgis).
"""

import json
import os
import sys
from pathlib import Path

# (QGIS runs --code's file with no __file__)
ROOT = Path(os.environ.get("QGIS_SHOTS_ROOT") or Path(__file__).resolve().parent.parent)
WORK = ROOT / "target" / "qgis-shots"
SIZE = (1500, 900)


# -- outside: starts QGIS ----------------------------------------------------------------------------------------------


def main():
    import argparse
    import glob
    import shutil
    import signal
    import subprocess
    import time

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--site", action="store_true", help="write the JPEGs of the site too (needs Pillow)")
    a = ap.parse_args()
    known = json.loads((ROOT / "tools" / "qgis_cases.json").read_text(encoding="utf-8"))
    names = a.cases or list(known)
    unknown = [n for n in names if n not in known]
    if unknown:
        sys.exit(f"no case {', '.join(unknown)} in tools/qgis_cases.json")
    found = sorted(glob.glob(r"C:\Program Files\QGIS*\bin\qgis-ltr.bat") + glob.glob(r"C:\Program Files\QGIS*\bin\qgis.bat"))
    qgis = os.environ.get("QGIS_BIN") or (found[-1] if found else shutil.which("qgis"))
    if not qgis:
        sys.exit("QGIS was not found: set QGIS_BIN")
    out = WORK / "out"
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        for f in (f"{n}-tool.png", f"{n}-map.png", f"{n}.json"):
            (out / f).unlink(missing_ok=True)
    exe = os.environ.get("JANUS_EXE") or str(ROOT / "target" / "release" / ("janus.exe" if os.name == "nt" else "janus"))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", JANUS_EXE=exe, JANUS_QGIS_TOOLS=str(ROOT / "qgis" / "provider"),
               QGIS_SHOTS=json.dumps({"cases": names, "threads": a.threads}), QGIS_SHOTS_ROOT=str(ROOT))
    args = [qgis, "--profiles-path", str(WORK / "profiles"), "--profile", "shots", "--nologo", "--noversioncheck",
            "--lang", "en", "--code", str(Path(__file__).resolve())]
    log = open(out / "qgis.log", "w", encoding="utf-8")
    settings = WORK / "profiles" / "profiles" / "shots" / "QGIS" / "QGIS3.ini"
    if not settings.exists():    # (numbers written as in English too, whatever the computer's language)
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_text("[locale]\noverrideFlag=true\nglobalLocale=en_US\nuserLocale=en_US\n", encoding="utf-8")
    pid, end = out / "pid.txt", out / "end.txt"
    pid.unlink(missing_ok=True)
    end.unlink(missing_ok=True)
    subprocess.run(args, env=env, stdout=log, stderr=log, check=False)
    # (QGIS's .bat starts it and returns)
    start = time.time()
    while not end.exists() and time.time() - start < a.timeout:
        time.sleep(0.5)
    if not end.exists():
        print(f"stopped after {a.timeout} s")
        if pid.exists():
            os.kill(int(pid.read_text()), signal.SIGTERM)
    failed = 0
    for n in names:
        try:
            r = json.loads((out / f"{n}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            r = {"error": "QGIS ended before it"}
        failed += "error" in r
        print(n, r.get("error") or f"{r['seconds']} s, {len(r['layers'])} layers", r.get("read") or "")
        if a.site and "error" not in r:
            from PIL import Image

            folder = ROOT / "site" / "assets" / "img" / "qgis"
            folder.mkdir(parents=True, exist_ok=True)
            for what in ("tool", "map"):
                Image.open(out / f"{n}-{what}.png").convert("RGB").save(folder / f"{n}-{what}.jpg", quality=88)
    return 1 if failed else 0


# -- inside QGIS -------------------------------------------------------------------------------------------------------


def inside():
    import time
    import traceback

    sys.path.insert(0, str(ROOT / "qgis"))
    from qgis.core import QgsApplication, QgsProject, QgsRasterLayer, QgsVectorLayer
    from qgis.PyQt.QtCore import QEventLoop, Qt, QTimer
    from qgis.PyQt.QtWidgets import QDockWidget, QToolBar
    from qgis.utils import iface

    from osgeo import gdal

    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")    # (no .aux.xml of statistics beside the examples' files)
    ask = json.loads(os.environ["QGIS_SHOTS"])
    cases = json.loads((ROOT / "tools" / "qgis_cases.json").read_text(encoding="utf-8"))
    out = WORK / "out"
    (out / "pid.txt").write_text(str(os.getpid()))
    window = iface.mainWindow()

    def wait(ms=300):
        loop = QEventLoop()
        QTimer.singleShot(ms, loop.quit)
        loop.exec() if hasattr(loop, "exec") else loop.exec_()

    def tidy():
        """The window as a user of the toolbox has it: the layers, the map and the toolbox."""
        window.resize(*SIZE)
        for bar in window.findChildren(QToolBar):
            bar.setVisible(bar.objectName() in ("mFileToolBar", "mMapNavToolBar", "mAttributesToolBar"))
        for dock in window.findChildren(QDockWidget):
            dock.setVisible(dock.objectName() in ("Layers", "ProcessingToolbox"))
        docks = {d.objectName(): d for d in window.findChildren(QDockWidget)}
        window.resizeDocks([docks["Layers"], docks["ProcessingToolbox"]], [300, 330], Qt.Orientation.Horizontal)
        iface.messageBar().clearWidgets()
        return docks["ProcessingToolbox"]


    def show_provider(dock, tool):
        """Janus's tools open in the toolbox, the case's selected."""
        from qgis.PyQt.QtWidgets import QTreeView
        tree = next(iter(dock.findChildren(QTreeView)), None)
        if tree is None:
            return
        model = tree.model()
        tree.collapseAll()

        def walk(parent, depth):
            for r in range(model.rowCount(parent)):
                i = model.index(r, 0, parent)
                text = str(i.data())
                if depth == 0 and text.startswith("Janus") or depth == 1:
                    if walk(i, depth + 1) or depth == 0:
                        tree.expand(i)
                        if depth == 1:
                            return True
                elif depth == 2 and text == tool:
                    tree.setCurrentIndex(i)
                    tree.scrollTo(i, tree.PositionAtCenter if hasattr(tree, "PositionAtCenter")
                                  else tree.ScrollHint.PositionAtCenter)
                    return True
            return False

        walk(tree.rootIndex(), 0)

    def layer_of(path, name):
        vector = path.lower().endswith((".gpkg", ".shp", ".geojson"))
        made = QgsVectorLayer(path, name, "ogr") if vector else QgsRasterLayer(path, name)
        if not made.isValid():
            raise ValueError(f"{path} does not open")
        return made

    def points_of(raster, field, count):
        """Points at random pixels, with the raster's value there (none where it is 0): the same every time."""
        import random

        from qgis.core import QgsFeature, QgsGeometry, QgsPointXY
        ds = gdal.Open(raster)
        values, g, pick = ds.ReadAsArray(), ds.GetGeoTransform(), random.Random(1)
        layer = QgsVectorLayer(f"Point?crs={QgsRasterLayer(raster, 'r').crs().authid()}&field={field}:integer",
                               "reference", "memory")
        found, half = [], count // 2
        for changed in (True, False):    # (as many with a change as without)
            taken = 0
            while taken < half:
                r, c = pick.randrange(values.shape[0]), pick.randrange(values.shape[1])
                if (values[r, c] > 0) != changed:
                    continue
                f = QgsFeature(layer.fields())
                f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(g[0] + (c + 0.5) * g[1], g[3] + (r + 0.5) * g[5])))
                f.setAttributes([int(values[r, c]) if changed else None])
                found.append(f)
                taken += 1
        layer.dataProvider().addFeatures(found)
        layer.updateExtents()
        return layer

    def one(name, case):
        from processing.gui.AlgorithmDialog import AlgorithmDialog

        project = QgsProject.instance()
        project.clear()
        layers = {}
        for key, path in case.get("open", {}).items():
            layers[key] = layer_of(os.path.expandvars(path), key)
            project.addMapLayer(layers[key])

        def filled(parameters, results):
            def one_value(v):
                if isinstance(v, str) and v.startswith("@"):    # (an output of the run before)
                    return results[v[1:]]
                return layers.get(v, os.path.expandvars(v)) if isinstance(v, str) else v
            return {k: [one_value(x) for x in v] if isinstance(v, list) else one_value(v)
                    for k, v in parameters.items()}

        before = {}
        for run in case.get("first", []):
            import processing
            before |= processing.run(f"janus:{run['tool']}", {"THREADS": ask["threads"]}
                                     | filled(run["parameters"], before))
        params = filled(case["parameters"], before)
        if case.get("points"):    # reference points taken from a raster: [parameter, field, its values, how many]
            key, field, truth, count = case["points"]
            layers[key] = points_of(os.path.expandvars(truth), field, count)
            project.addMapLayer(layers[key])
            params |= {key: layers[key], "FIELD": field}
        alg = QgsApplication.processingRegistry().createAlgorithmById(f"janus:{case['tool']}")
        if alg is None:
            raise ValueError(f"no tool janus:{case['tool']}")
        title = alg.displayName()
        dialog = AlgorithmDialog(alg, False, window)
        dialog.setParameters(params | case.get("shown", {}))    # (no personal folder in a picture)
        dialog.resize(*case.get("window", (1000, 720)))
        dialog.show()
        wait(600)
        for step in case.get("scroll", []):
            from qgis.PyQt.QtWidgets import QScrollArea
            area = max(dialog.findChildren(QScrollArea), key=lambda s: s.widget().height() if s.widget() else 0)
            area.verticalScrollBar().setValue(int(step))
        wait(200)
        dialog.grab().save(str(out / f"{name}-tool.png"))
        dialog.close()

        import processing
        params.setdefault("THREADS", ask["threads"])    # (the window shows its own default)
        # what the window asks for by itself
        for d in alg.destinationParameterDefinitions():
            if d.createByDefault():
                params.setdefault(d.name(), "TEMPORARY_OUTPUT")
        t = time.time()
        from qgis.core import QgsProcessingFeedback
        said = QgsProcessingFeedback(False)
        got = processing.runAndLoadResults(alg, params, feedback=said)
        seconds = round(time.time() - t, 1)
        made = [x for x in project.mapLayers().values() if x.id() not in {v.id() for v in layers.values()}]
        root = project.layerTreeRoot()
        top = case.get("show")

        tops = [top] if isinstance(top, str) else top or []

        def named(x, name):    # (an EOF's name ends with its share of the variance)
            return x.name() == name or x.name().startswith(name + ":")

        if not all(any(named(x, t) for x in made) for t in tops):
            raise ValueError(f"no layer {top!r} among {[x.name() for x in made]}")
        for x in made:
            node = root.findLayer(x.id())
            on = not tops and x is made[0] or any(named(x, t) for t in tops)
            node.setItemVisibilityChecked(on)
            node.setExpanded(on)
            if on:
                iface.setActiveLayer(x)
        for v in layers.values():
            node = root.findLayer(v.id())
            node.setExpanded(False)
            node.setItemVisibilityChecked(v.name() in case.get("under", []))
            if v.name() in case.get("under", []) and isinstance(v, QgsVectorLayer):
                v.setOpacity(0.8)
        for x in made:
            if case.get("rgb") and isinstance(x, QgsRasterLayer) and x.bandCount() >= 3:
                from qgis.core import QgsContrastEnhancement, QgsMultiBandColorRenderer, QgsRasterMinMaxOrigin
                x.setRenderer(QgsMultiBandColorRenderer(x.dataProvider(), *case["rgb"]))
                x.setContrastEnhancement(QgsContrastEnhancement.StretchToMinimumMaximum,
                                         QgsRasterMinMaxOrigin.CumulativeCut)
        dock = tidy()
        show_provider(dock, title)
        canvas = iface.mapCanvas()
        wait(300)
        shown = next((x for x in made if root.findLayer(x.id()).isVisible()), None)
        if case.get("extent"):
            from qgis.core import QgsRectangle
            canvas.setExtent(QgsRectangle(*case["extent"]))
        elif shown is not None:
            project.setCrs(shown.crs())
            iface.setActiveLayer(shown)
            iface.zoomToActiveLayer()
        canvas.refresh()
        canvas.waitWhileRendering()
        wait(500)
        canvas.waitWhileRendering()
        table = next((x for x in made if isinstance(x, QgsVectorLayer) and not x.isSpatial()), None)
        if table is not None and top is None:    # a table: QGIS's window of its rows
            shown_table = iface.showAttributeTable(table)
            shown_table.resize(*case.get("table", (1000, 520)))
            wait(800)
            shown_table.grab().save(str(out / f"{name}-map.png"))
            shown_table.close()
        elif not made:    # (nothing to map: what the run says)
            again = QgsApplication.processingRegistry().createAlgorithmById(f"janus:{case['tool']}")    # (alg is gone)
            log = AlgorithmDialog(again, False, window)
            log.resize(*case.get("window", (1000, 720)))
            log.show()
            for line in said.textLog().splitlines():
                log.pushInfo(line)
            log.showLog()
            wait(500)
            log.grab().save(str(out / f"{name}-map.png"))
            log.close()
        else:
            window.grab().save(str(out / f"{name}-map.png"))
        stats = {}
        for x in made:
            if isinstance(x, QgsRasterLayer):
                s = x.dataProvider().bandStatistics(1, sampleSize=250000)
                stats[x.name()] = [round(v, 4) for v in (s.minimumValue, s.mean, s.maximumValue)]
            else:
                stats[x.name()] = [x.featureCount()]
        # the values the tutorials publish: [layer, x, y, value, tolerance], of the first band or of "band"
        from qgis.core import QgsPointXY
        wrong, read = [], []
        for ends, x, y, value, within, *band in case.get("expect", []):
            layer = next((v for v in made if named(v, ends)), None)
            if layer is None:
                wrong.append(f"no layer {ends!r}")
                continue
            v, ok = layer.dataProvider().sample(QgsPointXY(x, y), band[0] if band else 1)
            read.append([ends, v])
            if not ok or not abs(v - value) <= within:
                wrong.append(f"{ends}: {v} instead of {value} +- {within}")
        result = {"seconds": seconds, "layers": stats, "read": read, "results": {k: str(v) for k, v in got.items()}}
        if wrong:
            result["error"] = "; ".join(wrong)
        return result

    def go():
        try:
            import janus_qgis
            plugin = janus_qgis.classFactory(iface)
            plugin.initGui()
            if QgsApplication.processingRegistry().providerById("janus") is None:
                raise RuntimeError(f"Janus's tools did not load: {plugin.problem}")
            window.show()
            tidy()
            iface.newProject()
            for name in ask["cases"]:
                try:
                    r = one(name, cases[name])
                except Exception:
                    r = {"error": traceback.format_exc()}
                (out / f"{name}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        except Exception:
            (out / "inside.txt").write_text(traceback.format_exc(), encoding="utf-8")
        finally:
            (out / "end.txt").write_text("end")
            os._exit(0)

    QTimer.singleShot(3000, go)


if "QGIS_SHOTS" in os.environ and "qgis.utils" in sys.modules:
    inside()
elif __name__ == "__main__":
    sys.exit(main())
