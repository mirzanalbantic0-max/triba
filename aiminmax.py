import heapq
from itertools import combinations
import math
import time

from geometrija import (
    bbox_overlap,
    napravi_tris_edges,
    point_on_segment,
    segments_touch_or_cross,
    su_kolinearne,
    trougao_edges,
)

_TT_MAX = 8192


def _pripremi_koordinate(coords_all):
    return [tuple(p) for p in coords_all]


def _povrsina_trougla(p0, p1, p2):
    return 0.5 * abs(
        (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
    )


def _obim_trougla(p0, p1, p2):
    return (
        math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        + math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        + math.hypot(p0[0] - p2[0], p0[1] - p2[1])
    )


def trougao_dozvoljen_za_stanje(
    indeksi,
    coords_all,
    used_points,
    sacuvani_trouglovi,
    _pts_cache=None,
    _tris_edges_cache=None,
):
    i0, i1, i2 = indeksi
    if i0 in used_points or i1 in used_points or i2 in used_points:
        return False

    pts_all = _pts_cache if _pts_cache is not None else _pripremi_koordinate(coords_all)
    p0, p1, p2 = pts_all[i0], pts_all[i1], pts_all[i2]

    if su_kolinearne(p0, p1, p2):
        return False

    edges_new = trougao_edges((p0, p1, p2))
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
    p0, p1, p2 = pts_all[indeksi[0]], pts_all[indeksi[1]], pts_all[indeksi[2]]
    pts = (p0, p1, p2)

    novi_used.update(indeksi)

    min_x = min(p0[0], p1[0], p2[0]) - 1e-9
    max_x = max(p0[0], p1[0], p2[0]) + 1e-9
    min_y = min(p0[1], p1[1], p2[1]) - 1e-9
    max_y = max(p0[1], p1[1], p2[1]) + 1e-9

    for idx, pt in enumerate(pts_all):
        if idx in novi_used:
            continue
        x, y = pt
        if min_x <= x <= max_x and min_y <= y <= max_y:
            if (
                point_on_segment(pt, p0, p1)
                or point_on_segment(pt, p1, p2)
                or point_on_segment(pt, p2, p0)
            ):
                novi_used.add(idx)

    novi_tris = sacuvani_trouglovi + [pts]
    return novi_used, novi_tris


def _bliske_slobodne_tacke(pts_all, used_points, sacuvani_trouglovi=None, max_tacaka=18):
    total = len(pts_all)
    slobodne = [i for i in range(total) if i not in used_points]
    n = len(slobodne)
    if n <= max_tacaka:
        return slobodne

    if n <= 36:
        return slobodne[: max(max_tacaka, 24)]

    korak = max(1, n // 140)
    uzorak = slobodne[::korak][:140]

    cx = sum(pts_all[i][0] for i in uzorak) / len(uzorak)
    cy = sum(pts_all[i][1] for i in uzorak) / len(uzorak)
    min_x = min(pts_all[i][0] for i in uzorak)
    max_x = max(pts_all[i][0] for i in uzorak)
    min_y = min(pts_all[i][1] for i in uzorak)
    max_y = max(pts_all[i][1] for i in uzorak)

    sidra = [
        (cx, cy),
        (min_x, min_y),
        (max_x, max_y),
        (min_x, max_y),
        (max_x, min_y),
    ]

    if sacuvani_trouglovi:
        zadnji = sacuvani_trouglovi[-1]
        zx = (zadnji[0][0] + zadnji[1][0] + zadnji[2][0]) / 3.0
        zy = (zadnji[0][1] + zadnji[1][1] + zadnji[2][1]) / 3.0
        sidra.insert(0, (zx, zy))

    odabrane = []
    seen = set()
    kvota = max(2, max_tacaka // len(sidra))

    for sx, sy in sidra:
        if len(odabrane) >= max_tacaka:
            break
        preostale = [i for i in uzorak if i not in seen]
        if not preostale:
            break
        bliske = heapq.nsmallest(
            min(kvota, len(preostale), max_tacaka - len(odabrane)),
            preostale,
            key=lambda i: (pts_all[i][0] - sx) ** 2 + (pts_all[i][1] - sy) ** 2,
        )
        for i in bliske:
            seen.add(i)
            odabrane.append(i)

    if len(odabrane) < max_tacaka:
        for i in uzorak:
            if i not in seen:
                seen.add(i)
                odabrane.append(i)
                if len(odabrane) >= max_tacaka:
                    break

    return odabrane[:max_tacaka]


def _skor_kandidata(comb, pts_all, used_points, total_points):
    p0, p1, p2 = pts_all[comb[0]], pts_all[comb[1]], pts_all[comb[2]]
    min_x = min(p0[0], p1[0], p2[0]) - 1e-9
    max_x = max(p0[0], p1[0], p2[0]) + 1e-9
    min_y = min(p0[1], p1[1], p2[1]) - 1e-9
    max_y = max(p0[1], p1[1], p2[1]) + 1e-9

    dodatno = 0
    c_set = set(comb)
    for idx, pt in enumerate(pts_all):
        if idx in used_points or idx in c_set:
            continue
        x, y = pt
        if min_x <= x <= max_x and min_y <= y <= max_y:
            if (
                point_on_segment(pt, p0, p1)
                or point_on_segment(pt, p1, p2)
                or point_on_segment(pt, p2, p0)
            ):
                dodatno += 1

    povrsina = _povrsina_trougla(p0, p1, p2)
    obim = _obim_trougla(p0, p1, p2)
    slobodno_ratio = (total_points - len(used_points)) / max(1, total_points)

    if slobodno_ratio > 0.35:
        pov_clanak = -min(povrsina, 40.0) * 0.20
    else:
        pov_clanak = min(povrsina, 40.0) * 0.25

    return dodatno * 24.0 + pov_clanak - obim * 0.04


def generisi_poteze(
    coords_all,
    used_points,
    sacuvani_trouglovi,
    limit=14,
    _pts_cache=None,
    _tris_edges_cache=None,
):
    pts_all = _pts_cache if _pts_cache is not None else _pripremi_koordinate(coords_all)
    tris_edges = (
        _tris_edges_cache
        if _tris_edges_cache is not None
        else napravi_tris_edges(sacuvani_trouglovi)
    )

    total_points = len(pts_all)
    slobodne_ukupno = total_points - len(used_points)
    if slobodne_ukupno <= 12:
        slobodne = [i for i in range(total_points) if i not in used_points]
        potezi = [
            comb
            for comb in combinations(slobodne, 3)
            if trougao_dozvoljen_za_stanje(
                comb, coords_all, used_points, sacuvani_trouglovi, pts_all, tris_edges
            )
        ]
        potezi.sort(
            key=lambda c: _skor_kandidata(c, pts_all, used_points, total_points),
            reverse=True,
        )
        return potezi[: max(limit, 24)]

    if slobodne_ukupno <= 36:
        max_kandidata = min(slobodne_ukupno, 22)
    else:
        max_kandidata = 15 if total_points >= 300 else 18

    kandidati = _bliske_slobodne_tacke(
        pts_all, used_points, sacuvani_trouglovi=sacuvani_trouglovi, max_tacaka=max_kandidata
    )
    if len(kandidati) < 3:
        return []

    rangirani = []
    max_provjera = max(limit * 12, 140)
    provjereno = 0

    for comb in combinations(kandidati, 3):
        provjereno += 1
        if provjereno > max_provjera and len(rangirani) >= limit:
            break
        if trougao_dozvoljen_za_stanje(
            comb, coords_all, used_points, sacuvani_trouglovi, pts_all, tris_edges
        ):
            rangirani.append((_skor_kandidata(comb, pts_all, used_points, total_points), comb))

    rangirani.sort(key=lambda x: x[0], reverse=True)
    return [comb for _, comb in rangirani[:limit]]


def _broji_odgovore_protivnika(
    coords_all, used_points, sacuvani_trouglovi, pts_cache, tris_edges_cache, limit_provjere=28
):
    odgovori = generisi_poteze(
        coords_all,
        used_points,
        sacuvani_trouglovi,
        limit=limit_provjere,
        _pts_cache=pts_cache,
        _tris_edges_cache=tris_edges_cache,
    )
    return len(odgovori)


def _najbolji_po_blokadi(
    coords_all,
    used_points,
    sacuvani_trouglovi,
    potezi,
    pts_cache,
    tris_edges_cache,
    deadline,
    brojac,
    max_cvorova,
):
    """Dodatni trap/mobility check u korijenu: traži potez koji najviše sužava protivnika."""
    najbolji_potez = None
    najmanje_odgovora = float("inf")
    najvise_blokiranih = -1

    for p in potezi[:8]:
        if brojac[0] >= max_cvorova or time.perf_counter() >= deadline:
            break
        brojac[0] += 1
        nu, nt = primijeni_potez(p, coords_all, used_points, sacuvani_trouglovi, pts_cache)
        nt_edges = tris_edges_cache + [trougao_edges(nt[-1])]
        br_odg = _broji_odgovore_protivnika(
            coords_all, nu, nt, pts_cache, nt_edges, limit_provjere=24
        )
        blokirano = len(nu) - len(used_points)

        if br_odg == 0:
            return p, 0  # Trenutna pobjeda!

        if br_odg < najmanje_odgovora or (
            br_odg == najmanje_odgovora and blokirano > najvise_blokiranih
        ):
            najmanje_odgovora = br_odg
            najvise_blokiranih = blokirano
            najbolji_potez = p

    return najbolji_potez, najmanje_odgovora


def _ocjeni_sa_potezima(potezi, sacuvani_trouglovi, used_points, total_points, ai_igrac, na_redu):
    if not potezi:
        return -10_000 if na_redu == ai_igrac else 10_000

    slobodnih = total_points - len(used_points)
    znak = 1 if na_redu == ai_igrac else -1

    mobilnost = len(potezi) * 35.0 + slobodnih * 0.8
    if sacuvani_trouglovi:
        zadnji = sacuvani_trouglovi[-1]
        zadnja_pov = _povrsina_trougla(zadnji[0], zadnji[1], zadnji[2])
        pov_bonus = min(zadnja_pov, 30.0) * (0.15 if slobodnih > total_points * 0.35 else -0.25)
    else:
        pov_bonus = 0.0

    return znak * (mobilnost + pov_bonus)


def ocjeni_stanje(coords_all, used_points, sacuvani_trouglovi, ai_igrac, na_redu, _pts_cache=None):
    pts_all = _pts_cache if _pts_cache is not None else _pripremi_koordinate(coords_all)
    tris_edges = napravi_tris_edges(sacuvani_trouglovi)
    potezi = generisi_poteze(
        coords_all,
        used_points,
        sacuvani_trouglovi,
        limit=14,
        _pts_cache=pts_all,
        _tris_edges_cache=tris_edges,
    )
    return _ocjeni_sa_potezima(
        potezi, sacuvani_trouglovi, used_points, len(pts_all), ai_igrac, na_redu
    )


def _potpis_ivica(sacuvani_trouglovi):
    ivice = []
    for tri in sacuvani_trouglovi:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            pa = (round(a[0], 6), round(a[1], 6))
            pb = (round(b[0], 6), round(b[1], 6))
            ivice.append((pa, pb) if pa <= pb else (pb, pa))
    ivice.sort()
    return tuple(ivice)


def _kljuc_stanja(used_points, sacuvani_trouglovi, dubina, max_igrac, na_redu):
    return (
        frozenset(used_points),
        _potpis_ivica(sacuvani_trouglovi),
        dubina,
        max_igrac,
        na_redu,
    )


def _minimax_rekurzija(
    coords_all,
    used_points,
    sacuvani_trouglovi,
    dubina,
    alpha,
    beta,
    max_igrac,
    ai_igrac,
    na_redu,
    pts_cache,
    tris_edges_cache,
    deadline,
    brojac,
    max_cvorova,
    limit_poteza,
    prekinuto,
    tt,
    koristi_tt,
):
    potezi = generisi_poteze(
        coords_all,
        used_points,
        sacuvani_trouglovi,
        limit=limit_poteza,
        _pts_cache=pts_cache,
        _tris_edges_cache=tris_edges_cache,
    )

    slobodnih = len(pts_cache) - len(used_points)
    if not potezi:
        return (-10_000 if na_redu == ai_igrac else 10_000), None

    if dubina == 0 and slobodnih > 12:
        return (
            _ocjeni_sa_potezima(
                potezi, sacuvani_trouglovi, used_points, len(pts_cache), ai_igrac, na_redu
            ),
            potezi[0],
        )

    kljuc = None
    if koristi_tt and len(pts_cache) <= 100:
        kljuc = _kljuc_stanja(used_points, sacuvani_trouglovi, dubina, max_igrac, na_redu)
        cached = tt.get(kljuc)
        if cached is not None:
            return cached

    sljedeci = 2 if na_redu == 1 else 1
    najbolji_potez = potezi[0]
    lokalni_limit = max(6, limit_poteza - 2) if dubina >= 2 else limit_poteza
    sljedeca_dubina = dubina - 1 if dubina > 0 else 0

    if max_igrac:
        v = float("-inf")
        for p in potezi:
            brojac[0] += 1
            if brojac[0] >= max_cvorova or time.perf_counter() >= deadline:
                prekinuto[0] = True
                break
            nu, nt = primijeni_potez(p, coords_all, used_points, sacuvani_trouglovi, pts_cache)
            nt_edges = tris_edges_cache + [trougao_edges(nt[-1])]
            score, _ = _minimax_rekurzija(
                coords_all,
                nu,
                nt,
                sljedeca_dubina,
                alpha,
                beta,
                False,
                ai_igrac,
                sljedeci,
                pts_cache,
                nt_edges,
                deadline,
                brojac,
                max_cvorova,
                lokalni_limit,
                prekinuto,
                tt,
                koristi_tt,
            )
            if score > v:
                v, najbolji_potez = score, p
            alpha = max(alpha, v)
            if beta <= alpha:
                break
    else:
        v = float("inf")
        for p in potezi:
            brojac[0] += 1
            if brojac[0] >= max_cvorova or time.perf_counter() >= deadline:
                prekinuto[0] = True
                break
            nu, nt = primijeni_potez(p, coords_all, used_points, sacuvani_trouglovi, pts_cache)
            nt_edges = tris_edges_cache + [trougao_edges(nt[-1])]
            score, _ = _minimax_rekurzija(
                coords_all,
                nu,
                nt,
                sljedeca_dubina,
                alpha,
                beta,
                True,
                ai_igrac,
                sljedeci,
                pts_cache,
                nt_edges,
                deadline,
                brojac,
                max_cvorova,
                lokalni_limit,
                prekinuto,
                tt,
                koristi_tt,
            )
            if score < v:
                v, najbolji_potez = score, p
            beta = min(beta, v)
            if beta <= alpha:
                break

    rezultat = (v, najbolji_potez)
    if koristi_tt and kljuc is not None and not prekinuto[0] and len(tt) < _TT_MAX:
        tt[kljuc] = rezultat
    return rezultat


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
    max_cvorova=4000,
    max_vrijeme_s=0.30,
    koristi_tt=False,
):
    pts_cache = _pts_cache if _pts_cache is not None else _pripremi_koordinate(coords_all)
    tris_edges_cache = (
        _tris_edges_cache
        if _tris_edges_cache is not None
        else napravi_tris_edges(sacuvani_trouglovi)
    )
    deadline = _deadline if _deadline is not None else (time.perf_counter() + max_vrijeme_s)
    brojac = _brojac if _brojac is not None else [0]
    tt = {}

    velika_tabla = len(pts_cache) >= 300
    ciljna_dubina = 1 if (velika_tabla and dubina > 1) else max(1, dubina)
    limit_poteza = 8 if velika_tabla else 14

    korijen_potezi = generisi_poteze(
        coords_all,
        used_points,
        sacuvani_trouglovi,
        limit=limit_poteza,
        _pts_cache=pts_cache,
        _tris_edges_cache=tris_edges_cache,
    )
    if not korijen_potezi:
        return (-10_000 if na_redu == ai_igrac else 10_000), None

    # 1) Brzi trap/mobility check u korijenu — odmah hvata mat u 1 potezu
    blok_potez, br_odg = _najbolji_po_blokadi(
        coords_all,
        used_points,
        sacuvani_trouglovi,
        korijen_potezi,
        pts_cache,
        tris_edges_cache,
        deadline,
        brojac,
        max_cvorova,
    )
    if blok_potez is not None and br_odg == 0:
        return 10_000, blok_potez

    # 2) Dubina 1 kao siguran bazni rezultat
    prekinuto_d1 = [False]
    najbolji_score, najbolji_potez = _minimax_rekurzija(
        coords_all,
        used_points,
        sacuvani_trouglovi,
        1,
        alpha,
        beta,
        max_igrac,
        ai_igrac,
        na_redu,
        pts_cache,
        tris_edges_cache,
        deadline,
        brojac,
        max_cvorova,
        limit_poteza,
        prekinuto_d1,
        tt,
        koristi_tt,
    )

    if najbolji_potez is None and blok_potez is not None:
        najbolji_potez = blok_potez

    # 3) Iterativno produbljivanje: prihvati samo potpuno završenu dubinu
    for d in range(2, ciljna_dubina + 1):
        if brojac[0] >= max_cvorova or time.perf_counter() >= deadline:
            break
        prekinuto = [False]
        score, potez = _minimax_rekurzija(
            coords_all,
            used_points,
            sacuvani_trouglovi,
            d,
            alpha,
            beta,
            max_igrac,
            ai_igrac,
            na_redu,
            pts_cache,
            tris_edges_cache,
            deadline,
            brojac,
            max_cvorova,
            limit_poteza,
            prekinuto,
            tt,
            koristi_tt,
        )
        if not prekinuto[0] and potez is not None:
            najbolji_score, najbolji_potez = score, potez

    return najbolji_score, najbolji_potez