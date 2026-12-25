PyQtGraph's 3D Graphics System
==============================

The 3D graphics system in pyqtgraph is composed of a :class:`view widget <pyqtgraph.opengl.GLViewWidget>` and 
several graphics items (all subclasses of :class:`GLGraphicsItem <pyqtgraph.opengl.GLGraphicsItem.GLGraphicsItem>`) which 
can be added to a view widget.

PyQtGraph provides its own OpenGL rendering widgets. You can use them without
installing VisPy. See :ref:`how-does-it-compare-to` for a comparison of
visualization libraries that work with Qt.

The deprecated ``GLViewWidget.itemsAt()`` method requires PyOpenGL.

Contents:

.. toctree::
    :maxdepth: 2

    glviewwidget

    glgriditem
    glgraphitem
    glsurfaceplotitem
    glvolumeitem
    glimageitem
    glmeshitem
    gllineplotitem
    glaxisitem
    glgraphicsitem
    glscatterplotitem
    gltextitem
    meshdata
