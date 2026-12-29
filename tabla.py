from itertools import combinations
import heapq
import itertools
import random
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.widgets import Button, RadioButtons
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

rows = cols = 10
igrac = 1
brojac = 0
rezim_igre = "PvP"  # "PvP", "AI vs P", "AI vs Rand", "AI vs AI"
game_over = False
igra_pokrenuta = False
potez_u_toku = False
rezim_blokiranja = False
trenutni_potez = []
trouglovi = []
sacuvani_trouglovi = []
used_points = set()
blocked_points = set()

GRAY_COLOR = "#5a5d66"
BLOCKED_COLOR = "#2c2f38"
REMOVED_COLOR = "#991b1b"
RED_COLOR = "#ff2a1f"
BLUE_COLOR = "#00008B"
BG_COLOR = "#08090e"
LINE_COLOR = "#f59e0b"

fig, ax = plt.subplots(figsize=(11, 6), dpi=150)
fig.canvas.manager.set_window_title("Triba")
fig.patch.set_facecolor(BG_COLOR)
ax.set_facecolor(BG_COLOR)

x_coords = np.arange(cols)
y_coords = np.arange(rows)[::-1]
xx, yy = np.meshgrid(x_coords, y_coords)
points_x = xx.ravel()
points_y = yy.ravel()
coords_all = np.column_stack((points_x, points_y))

is_taken = np.zeros(len(points_x), dtype=int)
scatter = ax.scatter(points_x, points_y, s=220, c=GRAY_COLOR, edgecolors="none", zorder=3)

left_x = -1.8
right_x = cols - 1 + 1.8
left_line, = ax.plot([left_x, left_x], [-0.5, rows - 0.4], color=LINE_COLOR, linewidth=2.5)
right_line, = ax.plot([right_x, right_x], [-0.5, rows - 0.4], color=LINE_COLOR, linewidth=2.5)

ax.set_xlim(left_x - 0.6, right_x + 0.6)
ax.set_ylim(-0.7, rows - 0.3)
ax.set_aspect("equal")
ax.axis("off")

BASE_MSG = "Levi klik: biraj | Desni klik: poništi | B: izbaci tačke | R: reset"
status_text = ax.text(
    (cols - 1) / 2, -0.55, f"Tabla {rows}x{cols} | Režim: {rezim_igre} | {BASE_MSG}",
    color="#9ca3af", fontsize=8.5, ha="center", va="center"
)


def trougao_dozvoljen_brzo(indeksi, pts_all, used_set, tris_edges, eps=1e-9):
    if any(i in used_set for i in indeksi):
        return False

    p0, p1, p2 = pts_all[indeksi[0]], pts_all[indeksi[1]], pts_all[indeksi[2]]
    if su_kolinearne(p0, p1, p2, eps):
        return False

    new_edges = trougao_edges((p0, p1, p2))

    for old_edges in tris_edges:
        for ax_pt, bx_pt, minx1, maxx1, miny1, maxy1 in new_edges:
            for cx_pt, dx_pt, minx2, maxx2, miny2, maxy2 in old_edges:
                if not bbox_overlap(minx1, maxx1, miny1, maxy1, minx2, maxx2, miny2, maxy2, eps):
                    continue
                if segments_touch_or_cross(ax_pt, bx_pt, cx_pt, dx_pt, eps):
                    return False
    return True


def trougao_dozvoljen(indeksi):
    pts_all = [tuple(p) for p in coords_all]
    return trougao_dozvoljen_brzo(indeksi, pts_all, used_points, napravi_tris_edges(sacuvani_trouglovi))


def blokiraj_tacku_na_stranicama(indeksi):
    pts = [tuple(coords_all[i]) for i in indeksi]
    edges = [(pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0])]
    for i in indeksi:
        used_points.add(i)
    for idx, p in enumerate(coords_all):
        pt = tuple(p)
        if any(point_on_segment(pt, a, b) for a, b in edges):
            used_points.add(idx)


def je_tacka_u_trouglu(idx):
    pt = tuple(coords_all[idx])
    for tri in sacuvani_trouglovi:
        if pt in tri:
            return True
    return False


def izbaci_tacku(idx):
    if is_taken[idx] != 0 or je_tacka_u_trouglu(idx):
        status_text.set_text("Ne možeš izbaciti tačku koja je već u potezu ili trouglu.")
        return
    blocked_points.add(idx)
    used_points.add(idx)
    status_text.set_text(f"Izbačena tačka #{idx}. | B: izlaz iz režima izbacivanja")


def vrati_tacku(idx):
    if idx not in blocked_points:
        return
    blocked_points.remove(idx)
    pts = [tuple(coords_all[i]) for i in range(len(coords_all))]
    na_stranici = False
    for tri in sacuvani_trouglovi:
        edges = ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0]))
        if any(point_on_segment(pts[idx], a, b) for a, b in edges):
            na_stranici = True
            break
    if not na_stranici:
        used_points.discard(idx)
    status_text.set_text(f"Vraćena tačka #{idx}. | B: izlaz iz režima izbacivanja")


def pronadji_potez_brzo(pts_all, used_set, tris_edges, pokusaja=400, prozor_kandidata=14):
    slobodne = [i for i in range(len(pts_all)) if i not in used_set]
    n = len(slobodne)
    if n < 3:
        return None

    for _ in range(min(pokusaja, 180)):
        anchor = slobodne[random.randrange(n)]
        ax_pt, ay_pt = pts_all[anchor]
        uzorak = slobodne if n <= 60 else random.sample(slobodne, 60)
        bliske = heapq.nsmallest(
            min(prozor_kandidata, len(uzorak)),
            uzorak,
            key=lambda i: (pts_all[i][0] - ax_pt) ** 2 + (pts_all[i][1] - ay_pt) ** 2,
        )
        if len(bliske) >= 3:
            b, c = random.sample(bliske, 2)
            comb = (anchor, b, c)
            if trougao_dozvoljen_brzo(comb, pts_all, used_set, tris_edges):
                return comb

    for _ in range(pokusaja):
        comb = tuple(random.sample(slobodne, 3))
        if trougao_dozvoljen_brzo(comb, pts_all, used_set, tris_edges):
            return comb

    if n <= 28:
        for comb in itertools.islice(combinations(slobodne, 3), 10000):
            if trougao_dozvoljen_brzo(comb, pts_all, used_set, tris_edges):
                return comb

    return None


def ima_li_poteza():
    pts_all = [tuple(p) for p in coords_all]
    tris_edges = napravi_tris_edges(sacuvani_trouglovi)
    return pronadji_potez_brzo(pts_all, used_points, tris_edges) is not None


def refresh_colors():
    colors = np.where(
        is_taken == 1, RED_COLOR,
        np.where(is_taken == 2, BLUE_COLOR, GRAY_COLOR)
    )
    for idx in used_points:
        if is_taken[idx] == 0:
            colors[idx] = BLOCKED_COLOR
    for idx in blocked_points:
        if is_taken[idx] == 0:
            colors[idx] = REMOVED_COLOR
    scatter.set_color(colors)
    fig.canvas.draw_idle()


def find_nearest_point(event_x, event_y, max_dist=0.38):
    distances = np.hypot(points_x - event_x, points_y - event_y)
    idx = int(np.argmin(distances))
    return idx if distances[idx] <= max_dist else None


def nacrtaj_trougao(indeksi, igrac_id):
    coords = coords_all[indeksi]
    boja = RED_COLOR if igrac_id == 1 else BLUE_COLOR
    poly = Polygon(coords, closed=True, fill=False, edgecolor=boja, linewidth=2.2, zorder=2)
    ax.add_patch(poly)
    trouglovi.append(poly)
    sacuvani_trouglovi.append(tuple(tuple(p) for p in coords))
    blokiraj_tacku_na_stranicama(indeksi)


def _lokalni_minimax_ab(pts_all, used_set, tris, tris_edges, dubina, alpha, beta, max_igrac, ai_igrac, na_redu):
    slobodne = [i for i in range(len(pts_all)) if i not in used_set]
    if len(slobodne) > 12:
        slobodne = random.sample(slobodne, 12)

    limit_grana = 6 if cols >= 20 else 10
    potezi = []
    for comb in combinations(slobodne, 3):
        if trougao_dozvoljen_brzo(comb, pts_all, used_set, tris_edges):
            potezi.append(comb)
            if len(potezi) >= limit_grana:
                break

    if dubina == 0 or not potezi:
        if not potezi:
            val = -10_000 if na_redu == ai_igrac else 10_000
        else:
            znak = 1 if na_redu == ai_igrac else -1
            val = znak * len(potezi)
        return val, potezi[0] if potezi else None

    sljedeci = 2 if na_redu == 1 else 1
    najbolji = potezi[0]

    if max_igrac:
        v = float("-inf")
        for p in potezi:
            nu = set(used_set)
            pts = (pts_all[p[0]], pts_all[p[1]], pts_all[p[2]])
            edges = ((pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0]))
            for i in p:
                nu.add(i)
            for idx, pt in enumerate(pts_all):
                if idx not in nu and any(point_on_segment(pt, a, b) for a, b in edges):
                    nu.add(idx)
            novi_tris = tris + [pts]
            novi_edges = tris_edges + napravi_tris_edges([pts])
            score, _ = _lokalni_minimax_ab(
                pts_all, nu, novi_tris, novi_edges, dubina - 1, alpha, beta, False, ai_igrac, sljedeci
            )
            if score > v:
                v, najbolji = score, p
            alpha = max(alpha, v)
            if beta <= alpha:
                break
        return v, najbolji
    else:
        v = float("inf")
        for p in potezi:
            nu = set(used_set)
            pts = (pts_all[p[0]], pts_all[p[1]], pts_all[p[2]])
            edges = ((pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[0]))
            for i in p:
                nu.add(i)
            for idx, pt in enumerate(pts_all):
                if idx not in nu and any(point_on_segment(pt, a, b) for a, b in edges):
                    nu.add(idx)
            novi_tris = tris + [pts]
            novi_edges = tris_edges + napravi_tris_edges([pts])
            score, _ = _lokalni_minimax_ab(
                pts_all, nu, novi_tris, novi_edges, dubina - 1, alpha, beta, True, ai_igrac, sljedeci
            )
            if score < v:
                v, najbolji = score, p
            beta = min(beta, v)
            if beta <= alpha:
                break
        return v, najbolji


def je_ai_na_redu():
    if rezim_igre == "PvP":
        return False
    if rezim_igre in ("AI vs P", "AI vs Rand"):
        return igrac == 1
    if rezim_igre == "AI vs AI":
        return True
    return False


def je_random_na_redu():
    return rezim_igre == "AI vs Rand" and igrac == 2


def odigraj_random_potez():
    global igrac, game_over, potez_u_toku
    if game_over or potez_u_toku:
        return

    potez_u_toku = True
    try:
        pts_all = [tuple(p) for p in coords_all]
        tris_edges = napravi_tris_edges(sacuvani_trouglovi)
        potez = pronadji_potez_brzo(pts_all, used_points, tris_edges, pokusaja=500, prozor_kandidata=18)

        if potez:
            for i in potez:
                is_taken[i] = igrac
            nacrtaj_trougao(list(potez), igrac)
            igrac = 2 if igrac == 1 else 1
            if not ima_li_poteza():
                game_over = True
                gubitnik = igrac
                pobjednik = 2 if gubitnik == 1 else 1
                status_text.set_text(f"Kraj! Igrač {gubitnik} nema potez — pobjeđuje Igrač {pobjednik}.")
            else:
                status_text.set_text(f"Random igrač je odigrao. Na redu je Igrač {igrac} ({rezim_igre}).")
        else:
            game_over = True
            pobjednik = 2 if igrac == 1 else 1
            status_text.set_text(f"Kraj! Igrač {igrac} nema potez — pobjeđuje Igrač {pobjednik}.")

        refresh_colors()
    finally:
        potez_u_toku = False


def odigraj_ai_potez():
    global igrac, game_over, potez_u_toku
    if game_over or potez_u_toku:
        return

    potez_u_toku = True
    try:
        pts_all = [tuple(p) for p in coords_all]
        tris_edges = napravi_tris_edges(sacuvani_trouglovi)

        if pronadji_potez_brzo(pts_all, used_points, tris_edges) is None:
            game_over = True
            gubitnik = igrac
            pobjednik = 2 if gubitnik == 1 else 1
            status_text.set_text(f"Kraj! Igrač {gubitnik} nema potez — pobjeđuje Igrač {pobjednik}.")
            refresh_colors()
            return

        dubina = 1 if cols >= 10 else 2
        potez = None

        try:
            _, potez = minimax_ab(
                coords_all, used_points, sacuvani_trouglovi,
                dubina=dubina, alpha=float("-inf"), beta=float("inf"),
                max_igrac=True, ai_igrac=igrac, na_redu=igrac
            )
        except Exception:
            _, potez = _lokalni_minimax_ab(
                pts_all, used_points, sacuvani_trouglovi, tris_edges,
                dubina=dubina, alpha=float("-inf"), beta=float("inf"),
                max_igrac=True, ai_igrac=igrac, na_redu=igrac
            )

        if not potez:
            potez = pronadji_potez_brzo(pts_all, used_points, tris_edges)

        if potez:
            for i in potez:
                is_taken[i] = igrac
            nacrtaj_trougao(list(potez), igrac)
            igrac = 2 if igrac == 1 else 1
            if not ima_li_poteza():
                game_over = True
                gubitnik = igrac
                pobjednik = 2 if gubitnik == 1 else 1
                status_text.set_text(f"Kraj! Igrač {gubitnik} nema potez — pobjeđuje Igrač {pobjednik}.")
            else:
                status_text.set_text(f"AI je odigrao. Na redu je Igrač {igrac} ({rezim_igre}).")
        else:
            game_over = True
            pobjednik = 2 if igrac == 1 else 1
            status_text.set_text(f"Kraj! Igrač {igrac} nema potez — pobjeđuje Igrač {pobjednik}.")

        refresh_colors()
    finally:
        potez_u_toku = False


def reset_partije(nova_velicina=None, novi_rezim=None):
    global rows, cols, igrac, brojac, rezim_igre, game_over, igra_pokrenuta, potez_u_toku, rezim_blokiranja
    global x_coords, y_coords, xx, yy, points_x, points_y, coords_all, is_taken

    if nova_velicina is not None:
        rows = cols = nova_velicina
    if novi_rezim is not None:
        rezim_igre = novi_rezim

    igrac = 1
    brojac = 0
    game_over = False
    igra_pokrenuta = False
    potez_u_toku = False
    rezim_blokiranja = False
    trenutni_potez.clear()
    used_points.clear()
    blocked_points.clear()
    sacuvani_trouglovi.clear()
    for poly in trouglovi:
        poly.remove()
    trouglovi.clear()

    x_coords = np.arange(cols)
    y_coords = np.arange(rows)[::-1]
    xx, yy = np.meshgrid(x_coords, y_coords)
    points_x = xx.ravel()
    points_y = yy.ravel()
    coords_all = np.column_stack((points_x, points_y))
    is_taken = np.zeros(len(points_x), dtype=int)

    velicina_tacke = 220 if cols <= 10 else 65
    scatter.set_offsets(coords_all)
    scatter.set_sizes(np.full(len(points_x), velicina_tacke))

    left_x = -1.8
    right_x = cols - 1 + 1.8
    left_line.set_data([left_x, left_x], [-0.5, rows - 0.4])
    right_line.set_data([right_x, right_x], [-0.5, rows - 0.4])

    ax.set_xlim(left_x - 0.6, right_x + 0.6)
    ax.set_ylim(-0.7, rows - 0.3)
    status_text.set_position(((cols - 1) / 2, -0.55))
    status_text.set_text(
        f"Priprema: {rows}x{cols} | Režim: {rezim_igre} | B: izbaci tačke | Klikni Start"
    )
    refresh_colors()


def on_click(event):
    global igrac, brojac, game_over

    if event.inaxes != ax or event.xdata is None or event.ydata is None:
        return
    idx = find_nearest_point(event.xdata, event.ydata)
    if idx is None:
        return

    if rezim_blokiranja:
        if event.button == 1:
            izbaci_tacku(idx)
        elif event.button == 3:
            vrati_tacku(idx)
        refresh_colors()
        return

    if game_over or potez_u_toku or je_ai_na_redu() or je_random_na_redu():
        return

    if event.button == 1:
        if idx in used_points:
            status_text.set_text("Tačka je već iskorištena ili blokirana.")
            fig.canvas.draw_idle()
            return
        if is_taken[idx] == 0:
            is_taken[idx] = igrac
            trenutni_potez.append(idx)
            brojac += 1
        elif is_taken[idx] == igrac and idx in trenutni_potez:
            is_taken[idx] = 0
            trenutni_potez.remove(idx)
            brojac = max(0, brojac - 1)
        else:
            return

        if brojac >= 3:
            if trougao_dozvoljen(trenutni_potez):
                nacrtaj_trougao(trenutni_potez, igrac)
                trenutni_potez.clear()
                igrac = 2 if igrac == 1 else 1
                brojac = 0
                if not ima_li_poteza():
                    game_over = True
                    gubitnik = igrac
                    pobjednik = 2 if gubitnik == 1 else 1
                    status_text.set_text(f"Kraj! Igrač {gubitnik} nema potez — pobjeđuje Igrač {pobjednik}.")
                elif je_ai_na_redu():
                    odigraj_ai_potez()
                else:
                    status_text.set_text(f"Na redu je Igrač {igrac} ({rezim_igre}). | {BASE_MSG}")
            else:
                for i in trenutni_potez:
                    is_taken[i] = 0
                trenutni_potez.clear()
                brojac = 0
                status_text.set_text("Neispravan trougao (kolinearan, sječe ili dodiruje postojeći).")

        refresh_colors()

    elif event.button == 3:
        if idx in trenutni_potez:
            trenutni_potez.remove(idx)
            brojac = max(0, brojac - 1)
            is_taken[idx] = 0
            refresh_colors()


if __name__ == "__main__":
    rax_size = fig.add_axes([0.02, 0.58, 0.14, 0.17], facecolor="#141722")
    radio_size = RadioButtons(rax_size, ("6x6", "10x10", "20x20"), active=1)
    for label in radio_size.labels:
        label.set_color("#e5e7eb")
        label.set_fontsize(9)

    rax_mode = fig.add_axes([0.02, 0.27, 0.14, 0.26], facecolor="#141722")
    radio_mode = RadioButtons(rax_mode, ("PvP", "AI vs P", "AI vs Rand", "AI vs AI"), active=0)
    for label in radio_mode.labels:
        label.set_color("#e5e7eb")
        label.set_fontsize(9)

    bax = fig.add_axes([0.02, 0.14, 0.14, 0.08])
    btn_start = Button(bax, "Start", color="#1f2937", hovercolor="#374151")
    btn_start.label.set_color("#f9fafb")
    btn_start.label.set_fontsize(9.5)

    timer = fig.canvas.new_timer(interval=500)
    timer.single_shot = True

    def zakazi_sljedeci_potez():
        if igra_pokrenuta and not game_over and not rezim_blokiranja and (
            rezim_igre == "AI vs AI" or (rezim_igre == "AI vs Rand" and igrac == 2)
        ):
            timer.stop()
            timer.start()

    def on_timer():
        if not igra_pokrenuta or game_over or potez_u_toku or rezim_blokiranja:
            return
        if rezim_igre == "AI vs AI":
            odigraj_ai_potez()
            zakazi_sljedeci_potez()
        elif rezim_igre == "AI vs Rand" and igrac == 2:
            odigraj_random_potez()
            if not game_over and rezim_igre == "AI vs Rand" and igrac == 1:
                odigraj_ai_potez()
            zakazi_sljedeci_potez()
        if game_over:
            btn_start.label.set_text("Start")
            fig.canvas.draw_idle()

    def pokreni_ili_pauziraj(event=None):
        global igra_pokrenuta, rezim_blokiranja
        if game_over:
            reset_partije()

        if rezim_blokiranja:
            rezim_blokiranja = False

        igra_pokrenuta = not igra_pokrenuta
        btn_start.label.set_text("Pauza" if igra_pokrenuta else "Start")

        if igra_pokrenuta:
            if rezim_igre in ("AI vs P", "AI vs Rand") and igrac == 1 and not potez_u_toku:
                odigraj_ai_potez()
            zakazi_sljedeci_potez()
        else:
            timer.stop()
            status_text.set_text(
                f"Pauzirano ({rows}x{cols}, {rezim_igre}) | B: izbaci tačke | Start za nastavak"
            )
        fig.canvas.draw_idle()

    def reset_i_zakazi(nova_velicina=None, novi_rezim=None):
        timer.stop()
        reset_partije(nova_velicina=nova_velicina, novi_rezim=novi_rezim)
        btn_start.label.set_text("Start")
        fig.canvas.draw_idle()

    def on_key(event):
        global rezim_blokiranja, brojac
        if event.key in ("r", "R"):
            timer.stop()
            reset_partije()
            btn_start.label.set_text("Start")
            fig.canvas.draw_idle()
        elif event.key in ("b", "B"):
            timer.stop()
            if trenutni_potez:
                for i in trenutni_potez:
                    is_taken[i] = 0
                trenutni_potez.clear()
                brojac = 0
            rezim_blokiranja = not rezim_blokiranja
            if rezim_blokiranja:
                status_text.set_text(
                    "REŽIM IZBACIVANJA: Levi klik izbacuje | Desni klik vraća | B za kraj"
                )
            else:
                status_text.set_text(f"Tabla {rows}x{cols} | Režim: {rezim_igre} | {BASE_MSG}")
                zakazi_sljedeci_potez()
            refresh_colors()
        elif event.key == " ":
            pokreni_ili_pauziraj()

    radio_size.on_clicked(lambda lbl: reset_i_zakazi(nova_velicina=int(lbl.split("x")[0])))
    radio_mode.on_clicked(lambda lbl: reset_i_zakazi(novi_rezim=lbl))
    btn_start.on_clicked(pokreni_ili_pauziraj)
    timer.add_callback(on_timer)

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.subplots_adjust(left=0.19, right=0.98, top=0.96, bottom=0.08)
    plt.show()