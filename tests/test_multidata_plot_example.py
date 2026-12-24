import random
import runpy
from pathlib import Path

import pyqtgraph as pg


def test_multidata_plot_example(qtbot, monkeypatch):
    path = Path(pg.__file__).parent / "examples" / "MultiDataPlot.py"
    random_state = random.getstate()
    try:
        example = runpy.run_path(str(path))
        qtbot.addWidget(example["win"])
        params = example["topParam"]
        plot = example["pltItem"]

        def unexpected_error(*args):
            raise AssertionError(args[-1])

        monkeypatch.setattr(pg.Qt.QtWidgets.QMessageBox, "critical", unexpected_error)
        for name in ("xtype", "ytype"):
            assert params[name] == "random"
            assert params.param(name).opts["limits"] == ["random", *example["values"]]
        assert params["symbol"] == "o"
        assert params.param("symbol").opts["limits"] == example["name_list"]

        # The initial Run action and repeated random choices must plot valid curves.
        for _ in range(20):
            params.activate()
            assert plot.listDataItems()

        # Selecting a specific single-curve axis also constrains random choices.
        params["xtype"] = "Single curve values"
        for _ in range(5):
            params.activate()
            assert plot.listDataItems()

        params["xtype"] = "random"
        params["ytype"] = "None (replaced by integer indices)"
        for _ in range(5):
            params.activate()
            assert plot.listDataItems()

        params["xtype"] = "None (replaced by integer indices)"
        params["ytype"] = "2D matrix"
        params["symbol"] = "s"
        params.activate()
        assert len(plot.listDataItems()) == 6
        assert all(curve.opts["symbol"] == "s" for curve in plot.listDataItems())
    finally:
        random.setstate(random_state)
