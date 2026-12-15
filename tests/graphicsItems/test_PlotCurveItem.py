import numpy as np
import pytest

import pyqtgraph as pg


def test_PlotCurveItem():
    p = pg.GraphicsLayoutWidget()
    p.resize(200, 150)
    p.ci.setContentsMargins(4, 4, 4, 4)  # default margins vary by platform
    p.show()
    v = p.addViewBox()
    data = np.array([1,4,2,3,np.inf,5,7,6,-np.inf,8,10,9,np.nan,-1,-2,0])
    c = pg.PlotCurveItem(data)
    v.addItem(c)
    v.autoRange()
    
    # Check auto-range works. Some platform differences may be expected.
    checkRange = np.array([[-1.1457564053237301, 16.145756405323731], [-3.076811473165955, 11.076811473165955]])
    assert np.allclose(v.viewRange(), checkRange)


@pytest.mark.parametrize("segmented", ["on", "off"])
@pytest.mark.parametrize("brush, outline", [(None, False), ("r", False), ("r", True)])
def test_step_fill_outline(segmented, brush, outline):
    curve = pg.PlotCurveItem(
        [4, 16, 28], [8, 12], stepMode="center", pen="w",
        fillLevel=24, brush=brush, fillOutline=outline, antialias=False,
    )
    curve.setSegmentedLineMode(segmented)
    image = pg.Qt.QtGui.QImage(32, 32, pg.Qt.QtGui.QImage.Format.Format_RGB32)
    image.fill(pg.mkColor("k"))
    painter = pg.Qt.QtGui.QPainter(image)
    try:
        curve.paint(painter, None, None)
    finally:
        painter.end()

    white = pg.mkColor("w")
    assert image.pixelColor(16, 10) == white
    assert image.pixelColor(10, 18) == pg.mkColor(brush or "k")
    edges = [(4, 18), (28, 18), (16, 24)]
    assert [image.pixelColor(x, y) == white for x, y in edges] == [outline] * 3
