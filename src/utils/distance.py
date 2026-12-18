from collections.abc import Callable, Iterable


def manhattan_distance(pos1: tuple[int, int], pos2: tuple[int, int]) -> int:
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def closest_position(
    pos: tuple[int, int],
    pos_iter: Iterable[tuple[int, int]],
    distance_func: Callable[
        [tuple[int, int], tuple[int, int]], int
    ] = manhattan_distance,
) -> tuple[int, int] | None:
    iterator = iter(pos_iter)
    try:
        closest_pos = next(iterator)
    except StopIteration:
        return None
    min_dist = distance_func(pos, closest_pos)
    for c in iterator:
        dist = distance_func(pos, c)
        if dist < min_dist:
            closest_pos = c
            min_dist = dist
    return closest_pos


def closest_ratio_position(
    warehouse,
    pos: tuple[int, int],
    pos_iter: Iterable[tuple[int, int]],
    distance_func: Callable[
        [tuple[int, int], tuple[int, int]], int
    ] = manhattan_distance,
) -> tuple[int, int] | None:
    cells_info = []
    min_ratio = 1
    for cell_pos in pos_iter:
        ratio = warehouse.get_storage_cell_occupancy_ratio(cell_pos)
        cells_info.append((cell_pos, ratio))
        min_ratio = min(min_ratio, ratio)

    min_ratio_cells = [c[0] for c in cells_info if c[1] == min_ratio]
    return closest_position(pos, min_ratio_cells, distance_func)
