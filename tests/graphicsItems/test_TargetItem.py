import pytest

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore
from tests.ui_testing import mouseDrag


@pytest.mark.parametrize("movable", [True, False])
def test_drag_label_in_secondary_viewbox(qapp, qtbot, monkeypatch, movable):
    monkeypatch.setitem(pg.CONFIG_OPTIONS, 'mouseRateLimit', -1)
    plot = pg.PlotWidget()
    qtbot.addWidget(plot)
    plot.resize(800, 400)
    plot.scene().minDragTime = 0
    plot.setRange(xRange=(0, 100), yRange=(-10, 10), padding=0)
    primary = plot.getViewBox()
    secondary = pg.ViewBox()
    plot.scene().addItem(secondary)
    secondary.setXLink(primary)
    secondary.setYRange(-2, 2, padding=0)
    plot.show()
    qapp.processEvents()
    secondary.setGeometry(primary.sceneBoundingRect())
    secondary.linkedViewChanged(primary, secondary.XAxis)

    target = pg.TargetItem(pos=(50, 0), label='Drag here', movable=movable)
    secondary.addItem(target)
    qapp.processEvents()
    label = target.label()
    start = label.mapToScene(label.boundingRect().center())
    delta = QtCore.QPointF(40, 30)
    before = target.mapToScene(QtCore.QPointF())
    old_range = primary.viewRange()
    mouseDrag(plot, start, start + delta, QtCore.Qt.MouseButton.LeftButton)

    if movable:
        assert primary.viewRange() == old_range
        moved = target.mapToScene(QtCore.QPointF()) - before
        assert abs(moved.x() - delta.x()) <= 1
        assert abs(moved.y() - delta.y()) <= 1
    else:
        assert target.pos() == pg.Point(50, 0)
        assert primary.viewRange() != old_range
