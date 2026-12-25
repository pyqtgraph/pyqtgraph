Introduction
============



What is pyqtgraph?
------------------

PyQtGraph is a graphics and user interface library for Python that provides
functionality commonly required in engineering and science applications. Its
primary goals are 1) to provide fast, interactive graphics for displaying data
(plots, video, etc.) and 2) to provide tools to aid in rapid application
development (for example, property trees such as used in Qt Designer).

PyQtGraph makes heavy use of the Qt GUI platform (via PyQt or PySide) for its
high-performance graphics and numpy for heavy number crunching. In particular,
pyqtgraph uses Qt's GraphicsView framework which is a highly capable graphics
system on its own; we bring optimized and simplified primitives to this
framework to allow data visualization with minimal effort.

It is known to run on Linux, Windows, and OSX


What can it do?
---------------

Amongst the core features of pyqtgraph are:

* Basic data visualization primitives: Images, line and scatter plots
* Fast enough for realtime update of video/plot data
* Interactive scaling/panning, averaging, FFTs, SVG/PNG export
* Widgets for marking/selecting plot regions
* Widgets for marking/selecting image region-of-interest and automatically
  slicing multi-dimensional image data
* Framework for building customized image region-of-interest widgets
* Docking system that replaces/complements Qt's dock system to allow more
  complex (and more predictable) docking arrangements
* ParameterTree widget for rapid prototyping of dynamic interfaces (Similar to
  the property trees in Qt Designer and many other applications)


.. _examples:

Examples
--------

PyQtGraph includes an extensive set of examples that can be accessed by
running either ``python -m pyqtgraph.examples`` or ::

    import pyqtgraph.examples
    pyqtgraph.examples.run()

This will start a launcher with a list of available examples. Select an item
from the list to view its source code and double-click an item to run the
example.


.. _how-does-it-compare-to:

Choosing a plotting library for a Qt application
------------------------------------------------

Consider which parts of your interface you want the library to provide.
For example, an image viewer might need a histogram, a region of interest
and a panel of editable settings.

* **PyQtGraph** provides Qt widgets you can combine in a layout.
  :class:`~pyqtgraph.ImageView` includes a histogram and controls for selecting
  image levels. Pair it with a :class:`~pyqtgraph.parametertree.ParameterTree`
  to edit application settings alongside the image.
* **VisPy** provides a GPU-accelerated canvas and a scene graph for building
  custom 2D and 3D visualizations. Its `Qt example
  <https://vispy.org/gallery/scene/realtime_data/ex01_embedded_vispy.html>`_
  shows how to embed the canvas and connect it to Qt controls.
* **Matplotlib** provides a figure canvas and navigation toolbar that you can
  `embed in a Qt application
  <https://matplotlib.org/stable/gallery/user_interfaces/embedding_in_qt_sgskip.html>`_.
  This can be useful if you already have plotting code that draws on
  Matplotlib axes.

For a broader comparison, see the `PyViz overviews
<https://pyviz.org/overviews/index.html>`_.
