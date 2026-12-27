ImageView
=========

.. autoclass:: pyqtgraph.ImageView
    :members:

    .. automethod:: pyqtgraph.ImageView.__init__

Region-of-interest plot
-----------------------

Select **ROI** to show a movable region of interest on the image and its
profile below. For a single image, the plot averages the selected pixels
across the ROI's local y direction, leaving one intensity value per position
along its local x direction. For a time series, it averages across both
spatial directions and plots one value per frame against time.

This example displays a left-to-right intensity ramp. Select **ROI** and
drag the region horizontally. The curve should rise from left to right,
and moving the region farther right should raise the profile.

.. code-block:: python

    import numpy as np
    import pyqtgraph as pg

    app = pg.mkQApp("ImageView ROI profile")
    pg.setConfigOptions(imageAxisOrder="row-major")

    # Each row has the same left-to-right intensity ramp.
    image = np.tile(np.arange(64, dtype=float), (32, 1))
    view = pg.ImageView()
    view.setImage(image)
    view.show()
    pg.exec()
