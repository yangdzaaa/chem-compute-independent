"""Multiwfn main 2, based on OH CPprop, paths and pathvalue table layouts."""

from types import SimpleNamespace

import pytest
from chem_compute_core._ester import grid_native_analysis as topology
from chem_compute_core._ester.surface_analysis import SurfaceError

SUMMARY = "# 1 CP: 3 (3,-1) ---> CP: 1 (3,-3)   Length: 1.38703\n"
PATHS = "1\nPath index: 1\n2\n0 0 1.34563352576\n0 0 -0.0413958131729\n"


def test_main2_menu_heading_recognized_before_optional_actions():
    menu = (
        "-------- Process paths --------\n"
        " 0 Return\n 1 Print summary of paths\n"
        " 4 Save points of all paths to paths.txt in current folder\n"
        " 8 Only retain bond paths (and corresponding CPs) connecting two specific molecular fragments"
    )
    assert topology.PATH_MENU in menu
    assert topology.path_endpoints(SUMMARY) == {1: (3, 1)}
    assert topology.path_endpoints(SUMMARY.replace("CP: 1 (3,-3)", "Unknown")) == {1: (3, None)}


@pytest.mark.parametrize(
    "summary",
    [
        SUMMARY * 2,
        SUMMARY.replace("CP: 1", "CP: *"),
        SUMMARY.replace("# 1", "# 0"),
        SUMMARY.replace("CP: 3", "CP: 0"),
    ],
)
def test_incomplete_or_duplicate_endpoint_cannot_be_rebound(summary):
    with pytest.raises(SurfaceError):
        topology.path_endpoints(summary)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "-1",
        "?",
        PATHS.split("-0.04")[0][:-4],
        PATHS.replace("index: 1", "index: 0"),
        PATHS.replace("\n2\n", "\n1\n").split("0 0 -")[0],
        PATHS + "1 2 3",
    ],
)
def test_truncated_path_coordinates_are_domain_errors(text):
    with pytest.raises(SurfaceError):
        topology.exported_positions(text)


@pytest.mark.parametrize("distance", ["1.3870", "NaN", "0.0000", "-1.3870", "1.3871"])
def test_path_distance_matches_export_precision(tmp_path, distance):
    def send(items):
        assert items == [1, "3", "5", "0"]
        (tmp_path / "pathvalue.txt").write_text(
            "1 0 0 1.34563353 0.0000 -0.15105573E+01\n"
            f"2 0 0 -0.04139581 {distance} -0.16071732E+06\n"
        )

    native = SimpleNamespace(send=send, wait=lambda _: "data has been outputted to pathvalue.txt")
    positions = topology.exported_positions(PATHS)[1]
    if distance == "1.3870":
        values, filename = topology.path_values(native, tmp_path, 1, "3", positions)
        assert values == [-1.5105573, -160717.32]
        assert filename == "path-1-function-3.txt" and (tmp_path / filename).is_file()
    else:
        with pytest.raises(SurfaceError):
            topology.path_values(native, tmp_path, 1, "3", positions)


def test_path_must_start_at_referenced_bond_and_end_at_assigned_nucleus():
    positions = topology.exported_positions(PATHS)[1]
    points = {
        3: {"type": "bond", "positionBohr": positions[0]},
        1: {"type": "nuclear", "positionBohr": [0, 0, -0.041395813173]},
        2: {"type": "nuclear", "positionBohr": [0, 0, 1.74884502075]},
    }
    topology.validate_path_endpoints(points, 3, 1, positions)
    topology.validate_path_endpoints(points, 3, None, positions)
    for first, last in [(3, 2), (1, 3), (3, 9), (3, 3), (9, None)]:
        with pytest.raises(SurfaceError):
            topology.validate_path_endpoints(points, first, last, positions)
