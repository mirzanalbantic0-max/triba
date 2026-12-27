import heapq
from itertools import combinations
import random
import time
from geometrija import (
    bbox_overlap,
    napravi_tris_edges,
    orient,
    point_on_segment,
    segments_touch_or_cross,
    su_kolinearne,
    trougao_edges,
)


def _pripremi_koordinate(coords_all):
    return [tuple(p) for p in coords_all]


def trougao_dozvoljen_za_stanje(
    indeksi,
    coords_all,
    used_points,
    sacuvani_trouglovi,
    _pts_cache=None,
    _tris_edges_cache=None,
):
    if any(i in used_points for i in indeksi):
        return False

    pts_all = _pts_cache if _pts_cache is not None else _pripremi_koordinate(coords_all)
    pts = (pts_all[indeksi[0]], pts_all[indeksi[1]], pts_all[indeksi[2]])

    if su_kolinearne(pts[0], pts[1], pts[2]):
        return False

    edges_new = trougao_edges(pts)
    tris_edges = (
        _tris_edges_cache
        if _tris_edges_cache is not None
        else napravi_tris_edges(sacuvani_trouglovi)
    )

    for old_edges in tris_edges:
        for ax, bx, minx1, maxx1, miny1, maxy1 in edges_new:
            for cx, dx, minx2, maxx2, miny2, maxy2 in old_edges:
                if not bbox_overlap(minx1, maxx1, miny1, maxy1, minx2, maxx2, miny2, maxy2):
                    continue
                if segments_touch_or_cross(ax, bx, cx, dx):
                    return False
    return True


def primijeni_potez(indeksi, coords_all, used_points, sacuvani_trouglovi, _pts_cache=None):
    pts_all = _pts_cache if _pts_cache is not None else _pripremi_koordinate(coords_all)
    novi_used = set(used_points)
    pts = (pts_all[indeksi[0]], pts_all[indeksi[1]], pts_all[indeksi[2]])
    edges = ((pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0]))

    for i in indeksi:
        novi_used.add(i)

    min_x = min(pts[0][0], pts[1][0], pts[2][0]) - 1e-9
    max_x = max(pts[0][0], pts[1][0], pts[2][0]) + 1e-9
    min_y = min(pts[0][1], pts[1][1], pts[2][1]) - 1e-9
    max_y = max(pts[0][1], pts[1][1], pts[2][1]) + 1e-9

    for idx, pt in enumerate(pts_all):
        if idx in novi_used:
            continue
        if not (min_x <= pt[0] <= max_x and min_y <= pt[1] <= max_y):
            continue
        if any(point_on_segment(pt, a, b) for a, b in edges):
            novi_used.add(idx)

    novi_tris = sacuvani_trouglovi + [pts]
    return novi_used, novi_tris


def _bliske_slobodne_tacke(pts_all, used_points, max_tacaka=10):
    slobodne = [i for i in range(len(pts_all)) if i not in used_points]
    if len(slobodne) <= max_tacaka:
        return slobodne

    uzorak = slobodne if len(slobodne) <= 80 else random.sample(slobodne, 80)
    cx = sum(pts_all[i][0] for i in uzorak) / len(uzorak)
    cy = sum(pts_all[i][1] for i in uzorak) / len(uzorak)

    pola = max_tacaka // 2
    bliske = heapq.nsmallest(
        pola,
        uzorak,
        key=lambda i: (pts_all[i][0] - cx) ** 2 + (pts_all[i][1] - cy) ** 2,
    )
    ostatak = [i for i in uzorak if i not in bliske]
    bliske.extend(random.sample(ostatak, min(len(ostatak), max_tacaka - len(bliske))))
    return bliske


def generisi_poteze(
    coords_all,
    used_points,
    sacuvani_trouglovi,
    limit=10,
    _pts_cache=None,
    _tris_edges_cache=None,
):
    pts_all = _pts_cache if _pts_cache is not None else _pripremi_koordinate(coords_all)
    tris_edges = (
        _tris_edges_cache
        if _tris_edges_cache is not None
        else napravi_tris_edges(sacuvani_trouglovi)
    )

    max_kandidata = 8 if len(pts_all) >= 300 else 10
    kandidati = _bliske_slobodne_tacke(pts_all, used_points, max_tacaka=max_kandidata)
    if len(kandidati) < 3:
        return []

    potezi = []
    max_provjera = limit * 4
    provjereno = 0

    for comb in combinations(kandidati, 3):
        provjereno += 1
        if provjereno > max_provjera and potezi:
            break
        if trougao_dozvoljen_za_stanje(
            comb, coords_all, used_points, sacuvani_trouglovi, pts_all, tris_edges
        ):
            potezi.append(comb)
            if len(potezi) >= limit:
                break

    return potezi


def _ocjeni_sa_potezima(potezi, used_points, total_points, ai_igrac, na_redu):
    if not potezi:
        return -10_000 if na_redu == ai_igrac else 10_000
    slobodnih = total_points - len(used_points)
    znak = 1 if na_redu == ai_igrac else -1
    return znak * (len(potezi) * 10 + slobodnih)


def ocjeni_stanje(coords_all, used_points, sacuvani_trouglovi, ai_igrac, na_redu, _pts_cache=None):
    pts_all = _pts_cache if _pts_cache is not None else _pripremi_koordinate(coords_all)
    tris_edges = napravi_tris_edges(sacuvani_trouglovi)
    potezi = generisi_poteze(
        coords_all, used_points, sacuvani_trouglovi, limit=6, _pts_cache=pts_all, _tris_edges_cache=tris_edges
    )
    return _ocjeni_sa_potezima(potezi, used_points, len(pts_all), ai_igrac, na_redu)


def minimax_ab(
    coords_all,
    used_points,
    sacuvani_trouglovi,
    dubina,
    alpha,
    beta,
    max_igrac,
    ai_igrac,
    na_redu,
    _pts_cache=None,
    _tris_edges_cache=None,
    _deadline=None,
    _brojac=None,
    max_cvorova=350,
    max_vrijeme_s=0.25,
):
    if _pts_cache is None:
        _pts_cache = _pripremi_koordinate(coords_all)
    if _tris_edges_cache is None:
        _tris_edges_cache = napravi_tris_edges(sacuvani_trouglovi)
    if _deadline is None:
        _deadline = time.perf_counter() + max_vrijeme_s
    if _brojac is None:
        _brojac = [0]

    efektivna_dubina = 1 if (len(_pts_cache) >= 300 and dubina > 1) else dubina
    limit_poteza = 5 if len(_pts_cache) >= 300 else 7

    potezi = generisi_poteze(
        coords_all,
        used_points,
        sacuvani_trouglovi,
        limit=limit_poteza,
        _pts_cache=_pts_cache,
        _tris_edges_cache=_tris_edges_cache,
    )

    if efektivna_dubina == 0 or not potezi:
        return (
            _ocjeni_sa_potezima(potezi, used_points, len(_pts_cache), ai_igrac, na_redu),
            potezi[0] if potezi else None,
        )

    sljedeci = 2 if na_redu == 1 else 1
    najbolji_potez = potezi[0]

    if max_igrac:
        v = float("-inf")
        for p in potezi:
            _brojac[0] += 1
            if _brojac[0] >= max_cvorova or time.perf_counter() >= _deadline:
                break
            nu, nt = primijeni_potez(p, coords_all, used_points, sacuvani_trouglovi, _pts_cache)
            nt_edges = _tris_edges_cache + [trougao_edges(nt[-1])]
            score, _ = minimax_ab(
                coords_all,
                nu,
                nt,
                efektivna_dubina - 1,
                alpha,
                beta,
                False,
                ai_igrac,
                sljedeci,
                _pts_cache,
                nt_edges,
                _deadline,
                _brojac,
                max_cvorova,
                max_vrijeme_s,
            )
            if score > v:
                v, najbolji_potez = score, p
            alpha = max(alpha, v)
            if beta <= alpha:
                break
        return v, najbolji_potez
    else:
        v = float("inf")
        for p in potezi:
            _brojac[0] += 1
            if _brojac[0] >= max_cvorova or time.perf_counter() >= _deadline:
                break
            nu, nt = primijeni_potez(p, coords_all, used_points, sacuvani_trouglovi, _pts_cache)
            nt_edges = _tris_edges_cache + [trougao_edges(nt[-1])]
            score, _ = minimax_ab(
                coords_all,
                nu,
                nt,
                efektivna_dubina - 1,
                alpha,
                beta,
                True,
                ai_igrac,
                sljedeci,
                _pts_cache,
                nt_edges,
                _deadline,
                _brojac,
                max_cvorova,
                max_vrijeme_s,
            )
            if score < v:
                v, najbolji_potez = score, p
            beta = min(beta, v)
            if beta <= alpha:
                break
        return v, najbolji_potez