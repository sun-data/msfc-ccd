import gc
import weakref
import pytest
import numpy as np
import astropy.units as u
import astropy.io.fits
import astropy.time
import named_arrays as na
import msfc_ccd
from . import test_images
from ..._tests import _shared

_camera = _shared.camera


class AbstractTestAbstractSensorData(
    test_images.AbstractTestAbstractCameraData,
):
    def test_taps(self, a: msfc_ccd.abc.AbstractSensorData):
        result = a.taps
        assert isinstance(result, msfc_ccd.TapData)

    def test_unbiased(
        self,
        a: msfc_ccd.abc.AbstractSensorData,
    ):
        super().test_unbiased(a)
        result = a.unbiased
        taps = result.taps
        assert isinstance(result, msfc_ccd.SensorData)
        assert np.abs(taps.outputs[taps.where_blank()].mean()) < 1 * u.DN
        assert np.abs(taps.outputs[taps.where_overscan()].mean()) < 1 * u.DN
        assert np.abs(result.outputs.mean()) > 0 * u.DN

    def test_active(
        self,
        a: msfc_ccd.abc.AbstractSensorData,
    ):
        super().test_active(a)
        sensor = a.camera.sensor
        num_nap = 2 * (sensor.num_blank + sensor.num_overscan)
        result = a.active
        assert isinstance(result, msfc_ccd.SensorData)
        assert result.shape[a.axis_x] == a.shape[a.axis_x] - num_nap
        assert result.shape[a.axis_y] == a.shape[a.axis_y]


@pytest.mark.parametrize(
    argnames="a",
    argvalues=[
        msfc_ccd.SensorData.from_fits(
            path=msfc_ccd.samples.path_dark_esis1,
            camera=_camera,
        ),
        msfc_ccd.SensorData.from_fits(
            path=na.ScalarArray(
                ndarray=np.array(
                    [
                        msfc_ccd.samples.path_dark_esis1,
                        msfc_ccd.samples.path_dark_esis3,
                    ]
                ),
                axes="channel",
            ),
            camera=_camera,
        ),
        msfc_ccd.SensorData.from_fits(
            path=na.ScalarArray(
                ndarray=np.array(
                    [
                        msfc_ccd.samples.path_dark_esis1,
                        msfc_ccd.samples.path_fe55_esis1,
                    ]
                ),
                axes="time",
            ),
            camera=_camera,
        ),
    ],
)
class TestSensorData(
    AbstractTestAbstractSensorData,
):

    def test_from_taps(
        self,
        a: msfc_ccd.SensorData,
    ):
        b = a.taps
        c = a.from_taps(b)

        assert np.all(a == c)


def test_from_fits_frees_buffer() -> None:
    """
    Check that the buffer the images are read into is freed with the result.

    Nothing may keep it alive once the result is gone, not even reference
    cycles waiting for the garbage collector.
    """
    path = na.ScalarArray(
        ndarray=np.array(
            [
                msfc_ccd.samples.path_dark_esis1,
                msfc_ccd.samples.path_fe55_esis1,
            ]
        ),
        axes="time",
    )
    gc.disable()
    try:
        a = msfc_ccd.SensorData.from_fits(path=path, camera=_camera)
        buffer = weakref.ref(a.outputs.ndarray.base)
        del a
        assert buffer() is None
    finally:
        gc.enable()


def test_from_fits_timestamp_is_end_of_exposure() -> None:
    """
    Check that the timestamp of each file is taken as the end of its exposure.

    The flight computer stamps an image when the first packet of its readout
    arrives, so the start of the exposure is the measured exposure time
    before the timestamp.
    """
    path = na.ScalarArray(
        ndarray=np.array(
            [
                msfc_ccd.samples.path_dark_esis1,
                msfc_ccd.samples.path_fe55_esis1,
            ]
        ),
        axes="time",
    )
    a = msfc_ccd.SensorData.from_fits(path=path, camera=_camera)

    tolerance = 1 * u.ms

    for index in path.ndindex():
        header = astropy.io.fits.getheader(path[index].ndarray)
        timestamp = astropy.time.Time(header["IMG_TS"], format="isot")
        exposure = _camera.calibrate_timedelta_exposure(header["MEAS_EXP"])

        assert exposure > 0 * u.s

        time_end = a.inputs.time_end[index].ndarray
        time_start = a.inputs.time_start[index].ndarray

        assert abs(time_end - timestamp) < tolerance
        assert abs(timestamp - time_start - exposure) < tolerance
