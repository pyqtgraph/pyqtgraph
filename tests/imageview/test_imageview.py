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


@pytest.mark.parametrize("times", [np.arange(-4, 5), np.array([-4])])
def test_timeline_initial_time(qtbot, times):
    iv = pg.ImageView()
    qtbot.addWidget(iv)
    frames = np.arange(len(times) * 6 * 8).reshape(len(times), 6, 8)
    iv.setImage(frames, xvals=times)

    assert iv.timeLine.value() == times[0]
    assert iv.timeIndex(iv.timeLine) == (0, times[0])
    assert iv.currentIndex == 0
    np.testing.assert_array_equal(iv.imageItem.image, frames[0])


def test_timeline_replace_range(qtbot):
    iv = pg.ImageView(discreteTimeLine=True)
    qtbot.addWidget(iv)
    frames = np.arange(9 * 6 * 8).reshape(9, 6, 8)
    iv.setImage(frames, xvals=np.arange(10, 19))
    iv.setCurrentIndex(3)
    changes = []
    iv.sigTimeChanged.connect(lambda index, time: changes.append((index, time)))

    # The previous bounds must not clamp the new start time.
    iv.setImage(frames, xvals=np.arange(-4, 5))
    assert changes == [(0, -4)]
    assert iv.timeLine.value() == -4
    assert iv.currentIndex == 0
    np.testing.assert_array_equal(iv.imageItem.image, frames[0])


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


def test_init_with_mode_and_imageitem():
    data = np.random.randint(256, size=(256, 256, 3))
    imgitem = pg.ImageItem(data)
    pg.ImageView(imageItem=imgitem, levelMode="rgba")
    assert(pg.image is not None)
