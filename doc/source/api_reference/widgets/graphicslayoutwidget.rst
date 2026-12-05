GraphicsLayoutWidget
====================

Column widths
-------------

Qt sizes columns using each item's size hints, including the space required
by plot titles and axes. Set equal fixed widths on the central grid layout
to align side-by-side plots. Choose a width at least as large as the widest
plot's minimum size and leave room for the grid spacing.

.. code-block:: python

    from math import ceil

    import pyqtgraph as pg
    from pyqtgraph.Qt import QtCore

    widget = pg.GraphicsLayoutWidget()
    left = widget.addPlot(title="Short title")
    right = widget.addPlot(title="Longer title")

    hint = QtCore.Qt.SizeHint.MinimumSize
    width = ceil(max(plot.effectiveSizeHint(hint).width() for plot in (left, right)))
    for column in (0, 1):
        widget.ci.layout_.setColumnFixedWidth(column, width)

Recompute the width if a title or axis label changes.

.. autoclass:: pyqtgraph.GraphicsLayoutWidget
    :members:

    .. automethod:: pyqtgraph.GraphicsLayoutWidget.__init__
