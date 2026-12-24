import pytest

import pyqtgraph as pg
from pyqtgraph.Qt import QtWidgets

app = pg.mkQApp()


def item_texts(tree):
    return [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]


def test_root_insertChildren():
    tree = pg.TreeWidget()
    tree.invisibleRootItem().addChild(QtWidgets.QTreeWidgetItem(['c']))
    tree.invisibleRootItem().insertChildren(0, [QtWidgets.QTreeWidgetItem(['a']), QtWidgets.QTreeWidgetItem(['b'])])
    assert item_texts(tree) == ['a', 'b', 'c']


def test_root_is_one_object():
    tree = pg.TreeWidget()
    assert tree.invisibleRootItem() is tree.invisibleRootItem()


def test_root_informs_the_items_added():
    class Item(QtWidgets.QTreeWidgetItem):
        changes = 0

        def treeWidgetChanged(self):
            self.changes += 1

    tree = pg.TreeWidget()
    item = Item(['a'])
    tree.invisibleRootItem().addChild(item)
    assert item.changes == 1


def test_root_of_a_deleted_tree():
    """The tree deletes its root item: the wrapper must not keep it, or it would use freed memory"""
    tree = pg.TreeWidget()
    root = tree.invisibleRootItem()
    tree.deleteLater()
    app.sendPostedEvents(None, pg.QtCore.QEvent.Type.DeferredDelete)
    with pytest.raises(RuntimeError):
        root.childCount()
