import numpy as np
import pytest

import pyqtgraph as pg

app = pg.mkQApp()


def test_nan_image():
    img = np.ones((10,10))
    img[0,0] = np.nan
    iv = pg.ImageView()
    iv.setImage(img)
    iv.show()
    iv.getImageItem().getHistogram()
    app.processEvents()
    iv.window().close()


def test_timeslide_snap():
    count = 31
    frames = np.ones((count, 10, 10))
    iv = pg.ImageView(discreteTimeLine=True)
    assert iv.nframes() == 0
    iv.setImage(frames, xvals=(np.linspace(0., 1., count)))
    iv.show()
    assert iv.nframes() == count
    speed = count / 2
    iv.play(speed)
    assert iv.playRate == speed
    iv.timeLine.setPos(0.51)  # side effect: also pauses playback
    assert iv.playRate == 0
    ind, val = iv.timeIndex(iv.timeLine)
    assert ind == count // 2
    assert val == 0.5
    iv.togglePause()  # restarts playback
    assert iv.playRate == speed
    iv.togglePause()  # pauses playback
    assert iv.playRate == 0
    iv.play()
    assert iv.playRate == speed


@pytest.mark.parametrize("axis_order", ["col-major", "row-major"])
@pytest.mark.parametrize("axes", ["xy", "yx", "xyc", "yxc"])
@pytest.mark.parametrize("height", [7, 11])
def test_roi_profile_axes(qtbot, axis_order, axes, height):
    iv = pg.ImageView(imageItem=pg.ImageItem(axisOrder=axis_order))
    qtbot.addWidget(iv)
    iv.roi.setPos((2, 3))
    iv.roi.setSize((7, height))
    # Each channel is an x ramp, independent of y.
    sizes = {"x": 20, "y": 16, "c": 3}
    shape = tuple(sizes[axis] for axis in axes)
    image = np.indices(shape)[axes.index("x")]
    iv.setImage(image, axes=tuple(axes))
    iv.roiChanged()

    assert len(iv.roiCurves) == (sizes["c"] if "c" in axes else 1)
    for curve in iv.roiCurves:
        np.testing.assert_allclose(curve.xData, np.arange(7))
        np.testing.assert_allclose(curve.yData, np.arange(2, 9))


def test_init_with_mode_and_imageitem():
    data = np.random.randint(256, size=(256, 256, 3))
    imgitem = pg.ImageItem(data)
    pg.ImageView(imageItem=imgitem, levelMode="rgba")
    assert(pg.image is not None)
