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
