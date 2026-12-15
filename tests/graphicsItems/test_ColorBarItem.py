import numpy as np

import pyqtgraph as pg

app = pg.mkQApp()


def test_set_image_item_disconnects_previous_mesh():
    data = np.arange(4.).reshape(2, 2)
    previous = pg.PColorMeshItem(data)
    current = pg.PColorMeshItem(data)
    bar = pg.ColorBarItem(values=(0, 10))
    other_bar = pg.ColorBarItem(values=(0, 10))
    other_bar.setImageItem(previous)
    bar.setImageItem([previous, current])
    bar.setImageItem(current)

    current.setLevels((2, 7))
    assert bar.levels() == (2, 7)

    previous.setLevels((9, 15))
    assert bar.levels() == (2, 7)
    assert other_bar.levels() == (9, 15)


def test_set_image_item_after_scene_clear():
    scene = pg.QtWidgets.QGraphicsScene()
    previous = pg.PColorMeshItem()
    scene.addItem(previous)
    bar = pg.ColorBarItem(values=(0, 10))
    bar.setImageItem(previous)

    # Qt deletes the mesh while its Python wrapper is still referenced.
    scene.clear()
    assert not pg.Qt.isQObjectAlive(previous)
    current = pg.PColorMeshItem()
    bar.setImageItem(current)
    current.setLevels((2, 7))
    assert bar.levels() == (2, 7)
