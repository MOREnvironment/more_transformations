import pytest


def test_decimal_year_refuses_other_types_with_type_error():
    import datetime

    from more_transformations import magnetic

    for bad in (object(), "2026", [2026.0]):
        with pytest.raises(TypeError):
            magnetic.decimal_year(bad)
    assert magnetic.decimal_year(datetime.datetime(2026, 7, 2, 12)) == magnetic.decimal_year(datetime.date(2026, 7, 2))


def test_field_ned_gives_the_field_vector_and_takes_a_batch():
    import numpy as np

    from more_transformations import magnetic

    lat, lon = np.array([63.43, 78.0]), np.array([10.40, 15.0])
    B, D, I = magnetic.field_ned(lat, lon, 100.0, date=2026.5)

    assert B.shape == (2, 3) and D.shape == (2,) and I.shape == (2,)
    for i in range(2):
        b, d, inc = magnetic.field_ned(lat[i], lon[i], 100.0, date=2026.5)
        assert b.tolist() == B[i].tolist() and d == D[i] and inc == I[i]
        assert d == magnetic.declination(lat[i], lon[i], 100.0, date=2026.5)
    np.testing.assert_allclose(np.degrees(np.arctan2(B[:, 1], B[:, 0])), D, atol=1e-12)
    np.testing.assert_allclose(np.degrees(np.arctan2(B[:, 2], np.hypot(B[:, 0], B[:, 1]))), I, atol=1e-12)


def test_decimal_year_of_none_is_the_utc_date_and_every_year_to_9999_is_accepted(monkeypatch):
    import datetime

    from more_transformations import magnetic

    seen = []

    class _Clock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            seen.append(tz)
            return datetime.datetime(2026, 12, 31, 23, 30, tzinfo=tz)

    monkeypatch.setattr(magnetic, "_Datetime", _Clock)
    assert magnetic.decimal_year() == magnetic.decimal_year(datetime.date(2026, 12, 31))
    assert seen == [datetime.timezone.utc]
    monkeypatch.undo()

    assert magnetic.decimal_year(datetime.date(9999, 1, 1)) == 9999.0
    assert magnetic.decimal_year(datetime.date(9999, 12, 31)) == 9999 + 364 / 365
    assert magnetic.decimal_year(datetime.date(2024, 12, 31)) == 2024 + 365 / 366  # leap year
    assert magnetic.decimal_year(datetime.date(2100, 12, 31)) == 2100 + 364 / 365  # 2100 is not a leap year


def test_field_ned_and_declination_refuse_non_finite_input_and_a_latitude_beyond_90_degrees():
    import math

    from more_transformations import magnetic

    nan, inf = float("nan"), float("inf")
    for f in (magnetic.field_ned, magnetic.declination):
        for name, bad in (("lat", nan), ("lat", 90.1), ("lat", -inf), ("lon", nan), ("lon", inf), ("h", nan), ("h", -inf)):
            args = dict(lat=63.4, lon=10.4, h=0.0)
            args[name] = bad
            with pytest.raises(ValueError, match=name):
                f(args["lat"], args["lon"], args["h"], date=2026.5)
        with pytest.raises(ValueError, match="lat"):  # one refused element refuses the batch
            f([63.4, -91.0], [10.4, 10.4], 0.0, date=2026.5)
        with pytest.raises(ValueError, match="lat"):  # the limit is pi / 2 in radians
            f(math.pi / 2 + 1e-9, 0.0, 0.0, date=2026.5, unit="rad")
        f(90.0, 0.0, 0.0, date=2026.5)  # the poles are accepted
        f(-math.pi / 2, 0.0, 0.0, date=2026.5, unit="rad")


# Table 6 of Chulliat, A., Brown, W., Nair, M., Gomez Perez, N., Young, L.-Y., Watson, C., Boneh, N., Beggan, C.,
# Meyer, B. and Paniccia, M. (2025). The US/UK World Magnetic Model for 2025-2030: Technical Report. NOAA National
# Centers for Environmental Information, doi:10.25923/prbc-s316, p. 27: WMM2025 test values, double precision.
# Columns: date, height [km], lat [deg], lon [deg], X, Y, Z [nT], I, D [deg].
_WMM2025_TABLE_6 = [
    (2025.0, 0, 80, 0, 6521.6, 145.9, 54791.5, 83.21, 1.28),
    (2025.0, 0, 0, 120, 39677.8, -109.6, -10580.2, -14.93, -0.16),
    (2025.0, 0, -80, 240, 6117.5, 15751.9, -52022.5, -72.00, 68.78),
    (2025.0, 100, 80, 0, 6216.0, 92.4, 52598.8, 83.26, 0.85),
    (2025.0, 100, 0, 120, 37688.6, -96.2, -10152.1, -15.08, -0.15),
    (2025.0, 100, -80, 240, 5907.6, 14780.3, -49540.7, -72.19, 68.21),
    (2027.5, 0, 80, 0, 6500.8, 294.5, 54869.4, 83.24, 2.59),
    (2027.5, 0, 0, 120, 39701.6, -167.4, -10381.8, -14.65, -0.24),
    (2027.5, 0, -80, 240, 6200.7, 15730.3, -51783.7, -71.92, 68.49),
    (2027.5, 100, 80, 0, 6196.7, 233.8, 52670.5, 83.29, 2.16),
    (2027.5, 100, 0, 120, 37711.5, -148.7, -9969.8, -14.81, -0.23),
    (2027.5, 100, -80, 240, 5984.0, 14760.1, -49317.7, -72.10, 67.93),
]


def test_field_ned_reproduces_the_published_wmm2025_test_values():
    import numpy as np

    from more_transformations import magnetic

    for date, h_km, lat, lon, X, Y, Z, I, D in _WMM2025_TABLE_6:
        B, d, i = magnetic.field_ned(lat, lon, h_km * 1000.0, date=date)
        # the table is rounded to 0.1 nT and 0.01 deg: half a unit, with a margin for the last digit
        np.testing.assert_allclose(B, [X, Y, Z], atol=0.06, rtol=0)
        assert abs(i - I) < 0.006 and abs(d - D) < 0.006
        assert magnetic.declination(lat, lon, h_km * 1000.0, date=date) == d
