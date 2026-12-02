from unittest import mock

import pytest

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore


def test_drag_target_label_in_secondary_view(qtbot):
    widget = pg.PlotWidget()
    qtbot.addWidget(widget)
    widget.resize(500, 400)
    widget.show()

    secondary = pg.ViewBox()
    widget.scene().addItem(secondary)
    secondary.setGeometry(widget.getViewBox().sceneBoundingRect())
    secondary.setRange(xRange=(0, 10), yRange=(0, 20))
    target = pg.TargetItem((4, 6), label="({0:.2f}, {1:.2f})")
    secondary.addItem(target)
    label = target.label()
    assert label.getViewBox() is secondary
    drag_endpoint = QtCore.QPointF(1, 2)
    movement = label.mapToView(drag_endpoint) - label.mapToView(QtCore.QPointF(0, 0))
    expected = target.pos() + movement

    left_button = QtCore.Qt.MouseButton.LeftButton
    hover = mock.Mock()
    hover.isExit.return_value = False
    getattr(label, "hoverEvent", lambda _: None)(hover)
    hover.acceptDrags.assert_called_once_with(left_button)

    drag = mock.Mock()
    drag.button.return_value = left_button
    drag.isStart.return_value = True
    drag.isFinish.return_value = False
    drag.buttonDownPos.return_value = QtCore.QPointF(0, 0)
    drag.pos.return_value = QtCore.QPointF(0, 0)
    label.mouseDragEvent(drag)

    drag.isStart.return_value = False
    drag.isFinish.return_value = True
    drag.pos.return_value = drag_endpoint
    with qtbot.waitSignal(target.sigPositionChangeFinished) as finished:
        label.mouseDragEvent(drag)
    assert target.pos().x() == pytest.approx(expected.x())
    assert target.pos().y() == pytest.approx(expected.y())
    assert finished.args == [target]
