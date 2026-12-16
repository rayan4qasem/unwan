import pytest
import shapely

from unwan.geo import gazetteer, official


def _square(x0: float, y0: float, size: float) -> list[tuple[float, float]]:
    return [(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size)]


def test_official_rings_inside_a_larger_ring_are_holes() -> None:
    geom = official._polygon([_square(1, 1, 1), _square(0, 0, 10), _square(20, 0, 2)])
    parts = list(shapely.get_parts(geom))
    assert len(parts) == 2  # the big square (with a hole) and the separate small one
    assert geom.area == pytest.approx(100 - 1 + 4)
    assert not geom.contains(shapely.Point(1.5, 1.5))  # the enclave is not in the district


def test_official_build_refuses_the_committed_gazetteer() -> None:
    with pytest.raises(SystemExit, match="official districts"):
        gazetteer.build("riyadh", districts_source="official")
