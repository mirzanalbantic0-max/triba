def orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def su_kolinearne(a, b, c, eps=1e-9):
    return abs(orient(a, b, c)) <= eps


def point_on_segment(p, a, b, eps=1e-9):
    if abs(orient(a, b, p)) > eps:
        return False
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def segments_touch_or_cross(a, b, c, d, eps=1e-9):
    o1, o2 = orient(a, b, c), orient(a, b, d)
    o3, o4 = orient(c, d, a), orient(c, d, b)
    if o1 * o2 < -eps and o3 * o4 < -eps:
        return True
    return (
        point_on_segment(c, a, b, eps)
        or point_on_segment(d, a, b, eps)
        or point_on_segment(a, c, d, eps)
        or point_on_segment(b, c, d, eps)
    )


def edge_with_bbox(a, b):
    return (a, b, min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1]))


def bbox_overlap(min_x1, max_x1, min_y1, max_y1, min_x2, max_x2, min_y2, max_y2, eps=1e-9):
    return not (
        max_x1 < min_x2 - eps
        or max_x2 < min_x1 - eps
        or max_y1 < min_y2 - eps
        or max_y2 < min_y1 - eps
    )


def trougao_edges(pts):
    return (
        edge_with_bbox(pts[0], pts[1]),
        edge_with_bbox(pts[1], pts[2]),
        edge_with_bbox(pts[2], pts[0]),
    )


def napravi_tris_edges(tris):
    return [trougao_edges(tri) for tri in tris]