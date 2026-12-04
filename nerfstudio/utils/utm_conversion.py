# Adapted from the utm package (https://github.com/Turbo87/utm), Copyright (c) Tobias Bieniek, MIT license.

"""WGS84 latitude / longitude -> UTM conversion, vectorized with numpy.

Adapted from the ``utm`` package (https://github.com/Turbo87/utm, MIT license). The constants are
the same as in the ``latlon_to_utm`` function of the RPC CUDA kernel (nerfacc/cuda/csrc/rpc_rays.cu).
"""

from __future__ import division

# For most use cases in this module, numpy is indistinguishable
# from math, except it also works on numpy arrays
try:
    import numpy as mathlib

    use_numpy = True
except ImportError:
    import math as mathlib

    use_numpy = False

__all__ = ["from_latlon"]

K0 = 0.9996

E = 0.00669438
E2 = E * E
E3 = E2 * E
E_P2 = E / (1 - E)

M1 = 1 - E / 4 - 3 * E2 / 64 - 5 * E3 / 256
M2 = 3 * E / 8 + 3 * E2 / 32 + 45 * E3 / 1024
M3 = 15 * E2 / 256 + 45 * E3 / 1024
M4 = 35 * E3 / 3072

R = 6378137

ZONE_LETTERS = "CDEFGHJKLMNPQRSTUVWXX"


class OutOfRangeError(ValueError):
    """Coordinates outside the valid UTM range."""

    pass


def in_bounds(x, lower, upper, upper_strict=False):
    """True if x (or all of its values) lies in the bounds."""
    if upper_strict and use_numpy:
        return lower <= mathlib.min(x) and mathlib.max(x) < upper
    elif upper_strict and not use_numpy:
        return lower <= x < upper
    elif use_numpy:
        return lower <= mathlib.min(x) and mathlib.max(x) <= upper
    return lower <= x <= upper


def check_valid_zone(zone_number, zone_letter):
    """Raises if the zone number or letter is invalid."""
    if not 1 <= zone_number <= 60:
        raise OutOfRangeError("zone number out of range (must be between 1 and 60)")

    if zone_letter:
        zone_letter = zone_letter.upper()

        if not "C" <= zone_letter <= "X" or zone_letter in ["I", "O"]:
            raise OutOfRangeError("zone letter out of range (must be between C and X)")


def mixed_signs(x):
    """True if x holds both negative and positive values."""
    return use_numpy and mathlib.min(x) < 0 and mathlib.max(x) >= 0


def negative(x):
    """True if x (or all of its values) is negative."""
    if use_numpy:
        return mathlib.max(x) < 0
    return x < 0


def mod_angle(value):
    """Returns angle in radians to be between -pi and pi"""
    return (value + mathlib.pi) % (2 * mathlib.pi) - mathlib.pi


def from_latlon(latitude, longitude, force_zone_number=None, force_zone_letter=None):
    """This function converts Latitude and Longitude to UTM coordinate

     Parameters
     ----------
     latitude: float or NumPy array
         Latitude between 80 deg S and 84 deg N, e.g. (-80.0 to 84.0)

     longitude: float or NumPy array
         Longitude between 180 deg W and 180 deg E, e.g. (-180.0 to 180.0).

     force_zone_number: int
         Zone number is represented by global map numbers of an UTM zone
         numbers map. You may force conversion to be included within one
         UTM zone number.  For more information see utmzones [1]_

     force_zone_letter: str
         You may force conversion to be included within one UTM zone
         letter.  For more information see utmzones [1]_

     Returns
     -------
     easting: float or NumPy array
         Easting value of UTM coordinates

     northing: float or NumPy array
         Northing value of UTM coordinates

     zone_number: int
         Zone number is represented by global map numbers of a UTM zone
         numbers map. More information see utmzones [1]_

     zone_letter: str
         Zone letter is represented by a string value. UTM zone designators
         can be accessed in [1]_


    .. _[1]: http://www.jaworski.ca/utmzones.htm
    """
    if not in_bounds(latitude, -80, 84):
        raise OutOfRangeError("latitude out of range (must be between 80 deg S and 84 deg N)")
    if not in_bounds(longitude, -180, 180):
        raise OutOfRangeError("longitude out of range (must be between 180 deg W and 180 deg E)")
    if force_zone_number is not None:
        check_valid_zone(force_zone_number, force_zone_letter)

    lat_rad = mathlib.radians(latitude)
    lat_sin = mathlib.sin(lat_rad)
    lat_cos = mathlib.cos(lat_rad)

    lat_tan = lat_sin / lat_cos
    lat_tan2 = lat_tan * lat_tan
    lat_tan4 = lat_tan2 * lat_tan2

    if force_zone_number is None:
        zone_number = latlon_to_zone_number(latitude, longitude)
    else:
        zone_number = force_zone_number

    if force_zone_letter is None:
        zone_letter = latitude_to_zone_letter(latitude)
    else:
        zone_letter = force_zone_letter

    lon_rad = mathlib.radians(longitude)
    central_lon = zone_number_to_central_longitude(zone_number)
    central_lon_rad = mathlib.radians(central_lon)

    n = R / mathlib.sqrt(1 - E * lat_sin**2)
    c = E_P2 * lat_cos**2

    a = lat_cos * mod_angle(lon_rad - central_lon_rad)
    a2 = a * a
    a3 = a2 * a
    a4 = a3 * a
    a5 = a4 * a
    a6 = a5 * a

    m = R * (
        M1 * lat_rad - M2 * mathlib.sin(2 * lat_rad) + M3 * mathlib.sin(4 * lat_rad) - M4 * mathlib.sin(6 * lat_rad)
    )

    easting = (
        K0 * n * (a + a3 / 6 * (1 - lat_tan2 + c) + a5 / 120 * (5 - 18 * lat_tan2 + lat_tan4 + 72 * c - 58 * E_P2))
        + 500000
    )

    northing = K0 * (
        m
        + n
        * lat_tan
        * (
            a2 / 2
            + a4 / 24 * (5 - lat_tan2 + 9 * c + 4 * c**2)
            + a6 / 720 * (61 - 58 * lat_tan2 + lat_tan4 + 600 * c - 330 * E_P2)
        )
    )
    if mixed_signs(latitude):
        raise ValueError("latitudes must all have the same sign")
    elif negative(latitude):
        northing += 10000000
    return easting, northing, zone_number, zone_letter


def latitude_to_zone_letter(latitude):
    # If the input is a numpy array, just use the first element
    # User responsibility to make sure that all points are in one zone
    """UTM zone letter of a latitude."""
    if use_numpy and isinstance(latitude, mathlib.ndarray):
        latitude = latitude.flat[0]

    if -80 <= latitude <= 84:
        return ZONE_LETTERS[int(latitude + 80) >> 3]
    else:
        return None


def latlon_to_zone_number(latitude, longitude):
    # If the input is a numpy array, just use the first element
    # User responsibility to make sure that all points are in one zone
    """UTM zone number of a latitude / longitude (Norway and Svalbard exceptions included)."""
    if use_numpy:
        if isinstance(latitude, mathlib.ndarray):
            latitude = latitude.flat[0]
        if isinstance(longitude, mathlib.ndarray):
            longitude = longitude.flat[0]

    if 56 <= latitude < 64 and 3 <= longitude < 12:
        return 32

    if 72 <= latitude <= 84 and longitude >= 0:
        if longitude < 9:
            return 31
        elif longitude < 21:
            return 33
        elif longitude < 33:
            return 35
        elif longitude < 42:
            return 37

    return int((longitude + 180) / 6) + 1


def zone_number_to_central_longitude(zone_number):
    """Central meridian of a UTM zone."""
    return (zone_number - 1) * 6 - 180 + 3
