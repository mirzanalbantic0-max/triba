import csv
import heapq
from itertools import combinations
import json
import random
import time
import numpy as np

from aiminmax import minimax_ab
from geometrija import (
    bbox_overlap,
    napravi_tris_edges,
    point_on_segment,
    segments_touch_or_cross,
    su_kolinearne,
    trougao_edges,
)


def je_neparna_tabla(rows, cols):
    return rows > 1 and cols > 1 and ((rows % 2 == 1) or (cols % 2 == 1))


def napravi_mrezu(rows, cols):
    x_coords = np.arange(cols)
    y_coords = np.arange(rows)[::-1]
    xx, yy = np.meshgrid(x_coords, y_coords)
    return np.column_stack((xx.ravel(), yy.ravel()))


def blokiraj_na_stranicama(indeksi, coords_all, used_points, eps=1e-9):
    pts = [tuple(coords_all[i]) for i in indeksi]
    edges = ((pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0]))
    for i in indeksi:
        used_points.add(i)
    for idx, p in enumerate(coords_all):
        pt = tuple(p)
        if any(point_on_segment(pt, a, b, eps) for a, b in edges):
            used_points.add(idx)


def trougao_dozvoljen_brzo(indeksi, pts_all, used_set, tris_edges, eps=1e-9):
    if any(i in used_set for i in indeksi):
        return False
    p0, p1, p2 = pts_all[indeksi[0]], pts_all[indeksi[1]], pts_all[indeksi[2]]
    if su_kolinearne(p0, p1, p2, eps):
        return False
    new_edges = trougao_edges((p0, p1, p2))
    for old_edges in tris_edges:
        for ax, bx, minx1, maxx1, miny1, maxy1 in new_edges:
            for cx, dx, minx2, maxx2, miny2, maxy2 in old_edges:
                if not bbox_overlap(minx1, maxx1, miny1, maxy1, minx2, maxx2, miny2, maxy2, eps):
                    continue
                if segments_touch_or_cross(ax, bx, cx, dx, eps):
                    return False
    return True


def svi_dozvoljeni_potezi(pts_all, used_set, tris_edges, max_poteza=None):
    slobodne = [i for i in range(len(pts_all)) if i not in used_set]
    potezi = []
    for comb in combinations(slobodne, 3):
        if trougao_dozvoljen_brzo(comb, pts_all, used_set, tris_edges):
            potezi.append(comb)
            if max_poteza is not None and len(potezi) >= max_poteza:
                break
    return potezi


def potpuna_pretraga_ishod(pts_all, used_set, tris_edges, na_redu, igrac1_id=1, memo=None, max_cvorova=25000, brojac=None):
    """
    Potpuna minimax pretraga za male table (npr. 3x3, 3x5).
    Vraca (pobjednik, najbolji_potez, prekinuto).
    """
    if memo is None:
        memo = {}
    if brojac is None:
        brojac = [0]

    potezi = svi_dozvoljeni_potezi(pts_all, used_set, tris_edges)
    if not potezi:
        return (2 if na_redu == 1 else 1), None, False

    kljuc = (
        frozenset(used_set),
        tuple(sorted((round(a[0], 6), round(a[1], 6), round(b[0], 6), round(b[1], 6))
                     for tri in tris_edges
                     for a, b, *_ in tri)),
        na_redu,
    )
    if kljuc in memo:
        return memo[kljuc][0], memo[kljuc][1], False

    najbolji_potez = potezi[0]
    for p in potezi:
        brojac[0] += 1
        if brojac[0] >= max_cvorova:
            return (igrac1_id if na_redu == 1 else (2 if na_redu == 1 else 1)), najbolji_potez, True

        nu = set(used_set)
        pts = (pts_all[p[0]], pts_all[p[1]], pts_all[p[2]])
        blokiraj_na_stranicama(p, pts_all, nu)
        nt_edges = tris_edges + [trougao_edges(pts)]
        sljedeci = 2 if na_redu == 1 else 1

        ishod, _, prekinuto = potpuna_pretraga_ishod(
            pts_all, nu, nt_edges, sljedeci, igrac1_id=igrac1_id, memo=memo, max_cvorova=max_cvorova, brojac=brojac
        )
        if prekinuto:
            return ishod, p, True
        if ishod == na_redu:
            memo[kljuc] = (na_redu, p)
            return na_redu, p, False

    gubitnik = na_redu
    pobjednik = 2 if gubitnik == 1 else 1
    memo[kljuc] = (pobjednik, najbolji_potez)
    return pobjednik, najbolji_potez, False


def slucajan_dozvoljen_potez(pts_all, used_set, tris_edges, rng, pokusaja=400, prozor=14):
    slobodne = [i for i in range(len(pts_all)) if i not in used_set]
    n = len(slobodne)
    if n < 3:
        return None

    for _ in range(min(pokusaja, 160)):
        anchor = slobodne[rng.randrange(n)]
        ax, ay = pts_all[anchor]
        uzorak = slobodne if n <= 60 else rng.sample(slobodne, 60)
        bliske = heapq.nsmallest(
            min(prozor, len(uzorak)),
            uzorak,
            key=lambda i: (pts_all[i][0] - ax) ** 2 + (pts_all[i][1] - ay) ** 2,
        )
        if len(bliske) >= 3:
            b, c = rng.sample(bliske, 2)
            comb = (anchor, b, c)
            if trougao_dozvoljen_brzo(comb, pts_all, used_set, tris_edges):
                return comb

    for _ in range(pokusaja):
        comb = tuple(rng.sample(slobodne, 3))
        if trougao_dozvoljen_brzo(comb, pts_all, used_set, tris_edges):
            return comb

    if n <= 24:
        for comb in combinations(slobodne, 3):
            if trougao_dozvoljen_brzo(comb, pts_all, used_set, tris_edges):
                return comb
    return None


def odigraj_partiju_neparno(rows, cols, ai_igrac, budzet_s, seed, blokirane_pocetne=None):
    if blokirane_pocetne:
        raise ValueError("Eksperimenti sa neparnim tablama po specifikaciji idu bez izbačenih tačaka.")

    rng_rand = random.Random(seed)
    rng_ai = random.Random(seed ^ 0x9E3779B9)

    coords_all = napravi_mrezu(rows, cols)
    pts_all = [tuple(p) for p in coords_all]
    used_points = set()
    sacuvani_trouglovi = []
    istorija = []

    igrac = 1
    ai_vremena = []
    fallback_potezi = 0
    ai_potezi = 0
    prvi_potez_ai = None

    while True:
        tris_edges = napravi_tris_edges(sacuvani_trouglovi)
        if igrac == ai_igrac:
            ai_potezi += 1
            t0 = time.perf_counter()
            dubina = 1 if max(rows, cols) >= 10 else 2
            state_before = random.getstate()
            random.seed(rng_ai.randrange(10**9))
            try:
                _, potez = minimax_ab(
                    coords_all,
                    used_points,
                    sacuvani_trouglovi,
                    dubina=dubina,
                    alpha=float("-inf"),
                    beta=float("inf"),
                    max_igrac=True,
                    ai_igrac=ai_igrac,
                    na_redu=igrac,
                    max_vrijeme_s=budzet_s,
                    koristi_tt=(len(pts_all) <= 100),
                    neparna_tabla=je_neparna_tabla(rows, cols),
                )
            finally:
                random.setstate(state_before)

            if not potez:
                fallback_potezi += 1
                potez = slucajan_dozvoljen_potez(pts_all, used_points, tris_edges, rng_ai)
            if igrac == 1 and prvi_potez_ai is None and potez is not None:
                prvi_potez_ai = list(potez)
            ai_vremena.append(time.perf_counter() - t0)
        else:
            potez = slucajan_dozvoljen_potez(pts_all, used_points, tris_edges, rng_rand)

        if not potez:
            pobjednik = 2 if igrac == 1 else 1
            return {
                "pobjednik": pobjednik,
                "ai_pobijedio": int(pobjednik == ai_igrac),
                "broj_poteza": len(istorija),
                "avg_ai_ms": (sum(ai_vremena) / len(ai_vremena) * 1000) if ai_vremena else 0.0,
                "max_ai_ms": (max(ai_vremena) * 1000) if ai_vremena else 0.0,
                "fallback_pct": (100.0 * fallback_potezi / max(1, ai_potezi)),
                "prvi_potez_ai": prvi_potez_ai,
                "seed": seed,
                "istorija": istorija,
            }

        pts = (pts_all[potez[0]], pts_all[potez[1]], pts_all[potez[2]])
        sacuvani_trouglovi.append(pts)
        blokiraj_na_stranicama(potez, coords_all, used_points)
        istorija.append({"igrac": igrac, "potez": list(potez)})
        igrac = 2 if igrac == 1 else 1


def pokreni_eksperimente_neparno(
    partija_po_ulozi=100,
    uloge=(1,),
    budzeti=None,
    izlaz_csv="rezultati_neparno.csv",
    porazi_jsonl="porazi_neparno.jsonl",
    seed_offset=0,
    provjeri_malu_potpunu=True,
):
    if budzeti is None:
        budzeti = {
            (3, 3): 0.25,
            (3, 5): 0.25,
            (5, 5): 0.30,
            (5, 7): 0.30,
            (7, 7): 0.30,
            (9, 9): 0.30,
        }

    table = [
        ("3x3", 3, 3),
        ("3x5", 3, 5),
        ("5x5", 5, 5),
        ("5x7", 5, 7),
        ("7x7", 7, 7),
        ("9x9", 9, 9),
    ]

    for _, r, c in table:
        if not je_neparna_tabla(r, c):
            raise ValueError(f"Tabla {r}x{c} ne ispunjava uslov za neparnu tablu.")

    redovi_csv = []
    with open(porazi_jsonl, "w", encoding="utf-8") as f_porazi:
        for naziv, r, c in table:
            budzet = budzeti.get((r, c), 0.30)

            potpun_pobjednik = None
            potpun_potez = None
            potpun_prekinuto = None
            if provjeri_malu_potpunu and (r * c) <= 15:
                coords_m = napravi_mrezu(r, c)
                pts_m = [tuple(p) for p in coords_m]
                potpun_pobjednik, potpun_potez, potpun_prekinuto = potpuna_pretraga_ishod(
                    pts_m, set(), [], na_redu=1, max_cvorova=20000
                )

            for ai_igrac in uloge:
                pobjede = 0
                avg_ms_lista = []
                max_ms_lista = []
                potezi_lista = []
                fallback_lista = []
                poklapanje_prvog = []

                for i in range(partija_po_ulozi):
                    seed = seed_offset + (r * 100 + c) * 100_000 + ai_igrac * 10_000 + i
                    res = odigraj_partiju_neparno(r, c, ai_igrac, budzet, seed)
                    pobjede += res["ai_pobijedio"]
                    avg_ms_lista.append(res["avg_ai_ms"])
                    max_ms_lista.append(res["max_ai_ms"])
                    potezi_lista.append(res["broj_poteza"])
                    fallback_lista.append(res["fallback_pct"])

                    if ai_igrac == 1 and potpun_potez is not None and not potpun_prekinuto:
                        poklapanje_prvog.append(int(res["prvi_potez_ai"] == list(potpun_potez)))

                    if not res["ai_pobijedio"]:
                        f_porazi.write(json.dumps({
                            "tabla": naziv,
                            "ai_igrac": ai_igrac,
                            "seed": seed,
                            "pobjednik": res["pobjednik"],
                            "broj_poteza": res["broj_poteza"],
                            "prvi_potez_ai": res["prvi_potez_ai"],
                            "istorija": res["istorija"],
                        }) + "\n")

                row = {
                    "tabla": naziv,
                    "neparna": int(je_neparna_tabla(r, c)),
                    "ai_igrac": ai_igrac,
                    "partija": partija_po_ulozi,
                    "pobjede_ai": pobjede,
                    "porazi_ai": partija_po_ulozi - pobjede,
                    "win_rate_pct": round(100.0 * pobjede / partija_po_ulozi, 2),
                    "budzet_ms": budzet * 1000,
                    "avg_ai_ms": round(float(np.mean(avg_ms_lista)), 2),
                    "max_ai_ms": round(float(np.max(max_ms_lista)), 2),
                    "avg_poteza": round(float(np.mean(potezi_lista)), 2),
                    "fallback_pct": round(float(np.mean(fallback_lista)), 2),
                    "potpun_pobjednik": potpun_pobjednik if potpun_pobjednik is not None else "",
                    "potpun_prekinuto": int(potpun_prekinuto) if potpun_prekinuto is not None else "",
                    "prvi_potez_match_pct": round(100.0 * float(np.mean(poklapanje_prvog)), 2) if poklapanje_prvog else "",
                }
                redovi_csv.append(row)
                print(row, flush=True)

    with open(izlaz_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(redovi_csv[0].keys()))
        writer.writeheader()
        writer.writerows(redovi_csv)


if __name__ == "__main__":
    pokreni_eksperimente_neparno(partija_po_ulozi=100, uloge=(1,), seed_offset=0)