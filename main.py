import argparse
import os

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Parameter
# ---------------------------------------------------------------------------
PAPER_W_MM, PAPER_H_MM = 297.0, 210.0   # A4 quer (lange Seite = Breite)
PX_PER_MM = 10                          # Maßstab der entzerrten Draufsicht
BORDER_MM = 3                           # Papierrand wegschneiden (Kantenartefakte)

# Pro Münze: (Soll-Durchmesser in mm, Wert in Cent, Toleranz in mm)
# Toleranz = max. erlaubte Abweichung des Messwerts vom Sollwert
# (50 ct ist laut Aufgabe ausgeschlossen)
COINS = {
    "1 ct":  (16.25,   1, 0.5),
    "2 ct":  (18.75,   2, 0.5),
    "10 ct": (19.75,  10, 0.5),
    "5 ct":  (21.25,   5, 0.5),
    "20 ct": (22.25,  20, 0.5),
    "1 €":   (23.25, 100, 0.65),
    "2 €":   (25.75, 200, 0.5),
}

DEBUG_DIR = "debug"
DEBUG = False


def save_debug(name, img):
    if DEBUG:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(DEBUG_DIR, name), img)


# ---------------------------------------------------------------------------
# Schritt 2: Papier finden
# ---------------------------------------------------------------------------
def find_paper_corners(img):
    """Liefert die 4 Papierecken (float32, 4x2) im Originalbild."""
    # Zum Suchen verkleinern -> schneller und robuster gegen Rauschen
    scale = 1000.0 / max(img.shape[:2])
    small = cv2.resize(img, None, fx=scale, fy=scale)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Papier = hell -> Otsu-Schwellwert
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Münzen im Papier "zumachen", damit die Papierkontur geschlossen ist
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    save_debug("01_papier_maske.png", bw)

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("Keine Kontur gefunden")
    paper = max(contours, key=cv2.contourArea)

    # Kontur zu Polygon vereinfachen, bis 4 Ecken übrig sind
    peri = cv2.arcLength(paper, True)
    for eps in np.linspace(0.01, 0.05, 9):
        approx = cv2.approxPolyDP(paper, eps * peri, True)
        if len(approx) == 4:
            break
    else:
        # TODO: robuster -> Kanten per Hough/Geraden-Fit, Ecken = Schnittpunkte
        raise RuntimeError(f"Papier hat nicht 4 Ecken (gefunden: {len(approx)})")

    corners = approx.reshape(4, 2).astype(np.float32) / scale

    if DEBUG:
        dbg = img.copy()
        for p in corners:
            cv2.circle(dbg, tuple(int(v) for v in p), 25, (0, 0, 255), -1)
        save_debug("02_ecken.png", dbg)
    return corners


# ---------------------------------------------------------------------------
# Schritt 3: Ecken sortieren
# ---------------------------------------------------------------------------
def order_corners(pts):
    """Sortiert zu: oben-links, oben-rechts, unten-rechts, unten-links."""
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()   # y - x
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    ordered = np.array([tl, tr, br, bl], dtype=np.float32)

    # Hochformat im Bild? -> um 90° weiterdrehen, damit die lange Seite
    # immer auf die 297-mm-Breite abgebildet wird
    top = np.linalg.norm(ordered[1] - ordered[0])
    left = np.linalg.norm(ordered[3] - ordered[0])
    if left > top:
        ordered = np.roll(ordered, -1, axis=0)
    return ordered


# ---------------------------------------------------------------------------
# Schritt 4: Homographie / Entzerrung
# ---------------------------------------------------------------------------
def rectify(img, corners):
    w, h = int(PAPER_W_MM * PX_PER_MM), int(PAPER_H_MM * PX_PER_MM)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(corners, dst)
    warped = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_CUBIC)

    b = int(BORDER_MM * PX_PER_MM)
    warped = warped[b:h - b, b:w - b]
    save_debug("03_entzerrt.png", warped)
    return warped, H


# ---------------------------------------------------------------------------
# Schritt 5: Münzen segmentieren
# ---------------------------------------------------------------------------
def segment_coins(warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Münzen dunkler als Papier -> invertierter Otsu: Münzen = weiß
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Optional (bei Schatten / silbernen Münzteilen) Sättigung dazunehmen:
    # hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    # _, sat = cv2.threshold(hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # mask = cv2.bitwise_or(mask, sat)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)    # Rauschen weg
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)   # kleine Löcher zu
    save_debug("04_maske.png", mask)
    return mask


# ---------------------------------------------------------------------------
# Schritt 6 + 7: Messen und Klassifizieren
# ---------------------------------------------------------------------------
def classify(d_mm):
    # nächstliegenden Sollwert suchen
    name, (d_ref, value, tol) = min(COINS.items(), key=lambda kv: abs(kv[1][0] - d_mm))
    # nur akzeptieren, wenn innerhalb der Toleranz DIESER Münze
    if abs(d_ref - d_mm) > tol:
        return None, 0
    return name, value


def measure_coins(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_area = np.pi * (12 * PX_PER_MM / 2) ** 2    # kleiner als 12 mm -> Rauschen
    coins = []
    for c in contours:
        if cv2.contourArea(c) < min_area or len(c) < 5:
            continue
        (cx, cy), (a1, a2), angle = cv2.fitEllipse(c)
        d_mm = min(a1, a2) / PX_PER_MM          # kleine Achse (Münzdicke!)
        name, value = classify(d_mm)
        coins.append(dict(center=(cx, cy), axes=(a1, a2), angle=angle,
                          d_mm=d_mm, name=name, value=value))
    return coins


def draw_result(warped, coins):
    out = warped.copy()
    for c in coins:
        color = (0, 180, 0) if c["name"] else (0, 0, 255)
        cv2.ellipse(out, (c["center"], c["axes"], c["angle"]), color, 4)
        label = f'{c["name"] or "?"} ({c["d_mm"]:.2f})'
        x, y = int(c["center"][0]), int(c["center"][1])
        cv2.putText(out, label, (x - 120, y - int(max(c["axes"]) / 2) - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
    return out


# ---------------------------------------------------------------------------
def main():
    global DEBUG
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?", default="IMG_2594.jpeg")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    DEBUG = args.debug

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Bild nicht lesbar: {args.image}")

    corners = order_corners(find_paper_corners(img))
    warped, _ = rectify(img, corners)
    mask = segment_coins(warped)
    coins = measure_coins(mask)

    total = 0
    print(f"{'Münze':>6} | {'Ø gemessen':>10}")
    for c in sorted(coins, key=lambda c: c["d_mm"]):
        print(f"{c['name'] or '?':>6} | {c['d_mm']:8.2f} mm")
        total += c["value"]
    print(f"\nGesamt: {total / 100:.2f} €")
    if any(c["name"] is None for c in coins):
        print("Achtung: nicht zuordenbare Objekte (rot markiert)")

    # Ergebnisbild im Verzeichnis von main.py speichern
    filename = os.path.splitext(os.path.basename(args.image))[0]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, f"ergebnis_{filename}.png")

    # Neues Ergebnisbild erzeugen
    result = draw_result(warped, coins)

    # Vorhandenes Ergebnisbild löschen
    if os.path.exists(output_path):
        os.remove(output_path)

    # Ergebnisbild neu speichern und Speichervorgang überprüfen
    if not cv2.imwrite(output_path, result):
        raise RuntimeError(f"Speichern fehlgeschlagen: {output_path}")

    print(f"Ergebnisbild erfolgreich gespeichert: {output_path}")


if __name__ == "__main__":
    main()