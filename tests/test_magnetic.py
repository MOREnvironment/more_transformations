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

