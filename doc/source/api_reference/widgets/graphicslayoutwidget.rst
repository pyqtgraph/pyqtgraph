GraphicsLayoutWidget
====================

Column widths
-------------

Qt sizes columns using each item's size hints, including space required by plot
titles and axes. Use ``constrainWidth=False`` for titles that should fit the
width assigned to their plot. This lets comparable plots resize together when
their titles have different lengths. Long titles are clipped to the title area.

.. code-block:: python

    import pyqtgraph as pg

    widget = pg.GraphicsLayoutWidget()
    left = widget.addPlot()
    right = widget.addPlot()
    left.setTitle("Short title", constrainWidth=False)
    right.setTitle("Longer title", constrainWidth=False)

.. autoclass:: pyqtgraph.GraphicsLayoutWidget
    :members:

    .. automethod:: pyqtgraph.GraphicsLayoutWidget.__init__
