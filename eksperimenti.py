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


def napravi_mrezu(n):
    x_coords = np.arange(n)
    y_coords = np.arange(n)[::-1]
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


def odigraj_partiju(n, ai_igrac, budzet_s, seed, blokirane_pocetne=None):
    rng_rand = random.Random(seed)
    rng_ai = random.Random(seed ^ 0x9E3779B9)

    coords_all = napravi_mrezu(n)
    pts_all = [tuple(p) for p in coords_all]
    used_points = set(blokirane_pocetne or ())
    sacuvani_trouglovi = []
    istorija = []

    igrac = 1
    ai_vremena = []
    fallback_potezi = 0
    ai_potezi = 0

    while True:
        tris_edges = napravi_tris_edges(sacuvani_trouglovi)
        if igrac == ai_igrac:
            ai_potezi += 1
            t0 = time.perf_counter()
            dubina = 1 if n >= 10 else 2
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
                    koristi_tt=(n <= 10),
                )
            finally:
                random.setstate(state_before)

            if not potez:
                fallback_potezi += 1
                potez = slucajan_dozvoljen_potez(pts_all, used_points, tris_edges, rng_ai)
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
                "seed": seed,
                "istorija": istorija,
            }

        pts = (pts_all[potez[0]], pts_all[potez[1]], pts_all[potez[2]])
        sacuvani_trouglovi.append(pts)
        blokiraj_na_stranicama(potez, coords_all, used_points)
        istorija.append({"igrac": igrac, "potez": list(potez)})
        igrac = 2 if igrac == 1 else 1


def pokreni_eksperimente(
    partija_po_ulozi=500,
    budzeti=None,
    izlaz_csv="rezultati.csv",
    porazi_jsonl="porazi.jsonl",
    seed_offset=0,
):
    if budzeti is None:
        budzeti = {6: 0.30, 10: 0.25, 20: 0.25}

    table = [
        ("6x6", 6, None),
        ("10x10", 10, None),
        ("20x20", 20, None),
    ]

    redovi_csv = []
    with open(porazi_jsonl, "w", encoding="utf-8") as f_porazi:
        for naziv, n, blokirane in table:
            budzet = budzeti[n]
            for ai_igrac in (1, 2):
                pobjede = 0
                avg_ms_lista = []
                max_ms_lista = []
                potezi_lista = []
                fallback_lista = []

                for i in range(partija_po_ulozi):
                    seed = seed_offset + n * 100_000 + ai_igrac * 10_000 + i
                    res = odigraj_partiju(n, ai_igrac, budzet, seed, blokirane_pocetne=blokirane)
                    pobjede += res["ai_pobijedio"]
                    avg_ms_lista.append(res["avg_ai_ms"])
                    max_ms_lista.append(res["max_ai_ms"])
                    potezi_lista.append(res["broj_poteza"])
                    fallback_lista.append(res["fallback_pct"])

                    if not res["ai_pobijedio"]:
                        f_porazi.write(json.dumps({
                            "tabla": naziv,
                            "ai_igrac": ai_igrac,
                            "seed": seed,
                            "broj_poteza": res["broj_poteza"],
                            "istorija": res["istorija"],
                        }) + "\n")

                row = {
                    "tabla": naziv,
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
                }
                redovi_csv.append(row)
                print(row, flush=True)

    with open(izlaz_csv, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(redovi_csv[0].keys()))
        writer.writeheader()
        writer.writerows(redovi_csv)


if __name__ == "__main__":
    pokreni_eksperimente(partija_po_ulozi=100, seed_offset=0)