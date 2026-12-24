import pytest

import pyqtgraph as pg

app = pg.mkQApp()


@pytest.mark.parametrize("widths", [(1, 4, 10), (10, 4, 1), (1, 10, 4)])
def test_bounds_use_widest_pen(widths):
    pens = [pg.mkPen('r', width=w, cosmetic=False) for w in widths]
    item = pg.BarGraphItem(x=[0, 1, 2], height=[1, 2, 3], width=1, pens=pens)

    # half of the widest pen is drawn outside of the bars
    assert item.dataBounds(0) == (-0.5 - 5, 2.5 + 5)
    assert item.dataBounds(1) == (0 - 5, 3 + 5)


@pytest.mark.parametrize("widths", [(1, 4, 10), (10, 4, 1), (1, 10, 4)])
def test_pixel_padding_uses_widest_cosmetic_pen(widths):
    pens = [pg.mkPen('r', width=w) for w in widths]
    item = pg.BarGraphItem(x=[0, 1, 2], height=[1, 2, 3], width=1, pens=pens)

    assert item.pixelPadding() == 5


def test_empty_pens():
    item = pg.BarGraphItem(x=[], height=[], width=1, pens=[])

    assert item.dataBounds(0) == (None, None)
