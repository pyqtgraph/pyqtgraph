import importlib

import numpy as np
import pytest

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui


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


# Use actual Qt pens and painter output, but stand in for the GL widget and
# native draw call. No OpenGL context is needed to verify dispatch/fallback.
@pytest.fixture
def native_paint_spy(monkeypatch):
    pg.mkQApp()
    module = importlib.import_module('pyqtgraph.graphicsItems.PlotCurveItem')

    class GLWidget:
        pass

    calls = []
    monkeypatch.setattr(module.OpenGLHelpers, 'GraphicsViewGLWidget', GLWidget)
    monkeypatch.setattr(pg.PlotCurveItem, 'paintGL',
                        lambda self, widget: calls.append(widget))
    return GLWidget(), calls


def make_pen(style):
    if style is None:
        return None
    pen = pg.mkPen('r', width=2)
    pen.setStyle(getattr(QtCore.Qt.PenStyle, style))
    if style == 'CustomDashLine':
        pen.setDashPattern([3.0, 2.0, 1.0, 2.0])
    return pen


def paint_image(curve, widget):
    image = QtGui.QImage(230, 40, QtGui.QImage.Format.Format_RGB32)
    image.fill(QtGui.QColor('black'))
    painter = QtGui.QPainter(image)
    # Prevent initialization of native GL state for the stand-in widget.
    # The native branch itself is observed through paintGL's spy.
    curve.glstate = object()
    try:
        curve.paint(painter, None, widget)
    finally:
        painter.end()
        curve.glstate = None
    return image


@pytest.mark.parametrize('kind', ['pen', 'shadowPen'])
@pytest.mark.parametrize('style, native', [
    (None, True),
    ('NoPen', True),
    ('SolidLine', True),
    ('DashLine', False),
    ('DotLine', False),
    ('DashDotLine', False),
    ('DashDotDotLine', False),
    ('CustomDashLine', False),
])
def test_opengl_pen_style_dispatch(native_paint_spy, kind, style, native):
    widget, calls = native_paint_spy
    pens = {'pen': make_pen('SolidLine'), 'shadowPen': make_pen('SolidLine')}
    pens[kind] = make_pen(style)
    curve = pg.PlotCurveItem([10., 210.], [20., 20.], **pens)
    paint_image(curve, widget)
    assert calls == ([widget] if native else [])


@pytest.mark.parametrize('kind', ['pen', 'shadowPen'])
def test_opengl_pen_style_change(native_paint_spy, kind):
    widget, calls = native_paint_spy
    curve = pg.PlotCurveItem([10., 210.], [20., 20.], pen=make_pen('SolidLine'))
    setter = curve.setPen if kind == 'pen' else curve.setShadowPen
    expected_counts = [1, 1, 2]
    for style, expected in zip(
        ('SolidLine', 'DashLine', 'SolidLine'), expected_counts
    ):
        setter(make_pen(style))
        paint_image(curve, widget)
        assert len(calls) == expected


@pytest.mark.parametrize('kind', ['pen', 'shadowPen'])
def test_opengl_dashed_fallback_pixels(native_paint_spy, kind):
    widget, calls = native_paint_spy
    pens = {'pen': None, 'shadowPen': None}
    pens[kind] = make_pen('DashLine')
    curve = pg.PlotCurveItem(
        [10., 210.], [20., 20.], antialias=False, **pens
    )
    fallback = paint_image(curve, widget)
    ordinary = paint_image(curve, None)
    assert calls == []
    assert fallback == ordinary
    # A dash pattern must actually paint multiple separated red intervals,
    # rather than merely producing the same blank or all-solid image.
    ink = [fallback.pixelColor(x, 20).red() > 128 for x in range(15, 205)]
    assert any(ink) and not all(ink)
    assert sum(a != b for a, b in zip(ink, ink[1:])) >= 4


def test_opengl_solid_fill_outline_preserves_native_branch(native_paint_spy):
    widget, calls = native_paint_spy
    curve = pg.PlotCurveItem(
        [10., 210.], [20., 20.], pen=make_pen('SolidLine'),
        fillLevel=5., brush=pg.mkBrush('b'), fillOutline=True,
        connect='all', antialias=False,
    )
    image = paint_image(curve, widget)
    assert calls == [widget]
    # Master adds the closing segments with QPainter following paintGL.
    # The spy does not render the fill, so this checks that existing path.
    assert image.pixelColor(100, 5).red() > 128


@pytest.mark.parametrize('kind', ['pen', 'shadowPen'])
def test_opengl_dashed_fill_outline_fallback(native_paint_spy, kind):
    widget, calls = native_paint_spy
    pens = {'pen': None, 'shadowPen': None}
    pens[kind] = make_pen('DashLine')
    curve = pg.PlotCurveItem(
        [10., 210.], [20., 20.], **pens,
        fillLevel=5., brush=pg.mkBrush('b'), fillOutline=True,
        connect='all', antialias=False,
    )
    fallback = paint_image(curve, widget)
    ordinary = paint_image(curve, None)
    assert calls == []
    assert fallback == ordinary
    ink = [fallback.pixelColor(x, 20).red() > 128 for x in range(15, 205)]
    assert any(ink) and not all(ink)
    assert sum(a != b for a, b in zip(ink, ink[1:])) >= 4


def test_opengl_mixed_curve_styles_are_item_local(native_paint_spy):
    widget, calls = native_paint_spy
    solid = pg.PlotCurveItem([10., 210.], [20., 20.],
                             pen=make_pen('SolidLine'))
    dashed = pg.PlotCurveItem([10., 210.], [20., 20.],
                              pen=make_pen('DashLine'))
    paint_image(solid, widget)
    paint_image(dashed, widget)
    paint_image(solid, widget)
    assert calls == [widget, widget]
