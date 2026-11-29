"""Hesaplamalı geometri fonksiyonları (kendi yazdığımız sürümler).

Tüm hesaplar metre cinsinden düzlem koordinatlarında (x, y) yapılır.
Enlem/boylam dönüşümü için basit eşdikdörtgen projeksiyon kullanılır;
bir ilçe ölçeğinde hata ihmal edilebilir düzeydedir.
"""
import math

import numpy as np

EARTH_RADIUS = 6371000.0


class Projection:
    """Enlem/boylamı, verilen merkez etrafında metre cinsinden (x, y)'ye çevirir."""

    def __init__(self, lat0, lon0):
        self.lat0 = lat0
        self.lon0 = lon0
        self.cos_lat0 = math.cos(math.radians(lat0))

    def to_xy(self, lat, lon):
        """Enlem/boylam -> (x, y) metre."""
        x = math.radians(lon - self.lon0) * EARTH_RADIUS * self.cos_lat0
        y = math.radians(lat - self.lat0) * EARTH_RADIUS
        return (x, y)

    def to_latlon(self, x, y):
        """(x, y) metre -> (enlem, boylam)."""
        lat = self.lat0 + math.degrees(y / EARTH_RADIUS)
        lon = self.lon0 + math.degrees(x / (EARTH_RADIUS * self.cos_lat0))
        return (lat, lon)


def distance(p, q):
    """İki nokta arasındaki Öklid mesafesi."""
    return math.hypot(p[0] - q[0], p[1] - q[1])


# ---------------------------------------------------------------- en yakın nokta / kenar

def nearest_point_index(point, points_array):
    """Noktaya en yakın noktanın indeksini kaba kuvvetle (tüm noktalara bakarak) bulur."""
    dx = points_array[:, 0] - point[0]
    dy = points_array[:, 1] - point[1]
    return int(np.argmin(dx * dx + dy * dy))


def nearest_segment_index(point, seg_start, seg_end):
    """Noktaya en yakın doğru parçasını bulur.

    Nokta her parçanın doğrusuna izdüşürülür, izdüşüm parametresi t [0, 1]
    aralığına kırpılır. Döndürür: (indeks, mesafe).
    """
    p = np.array(point)
    ab = seg_end - seg_start
    ap = p - seg_start
    len2 = (ab * ab).sum(axis=1)
    len2[len2 == 0] = 1e-12
    t = np.clip((ap * ab).sum(axis=1) / len2, 0.0, 1.0)
    closest = seg_start + ab * t[:, None]
    d2 = ((closest - p) ** 2).sum(axis=1)
    i = int(np.argmin(d2))
    return i, math.sqrt(d2[i])


# ---------------------------------------------------------------- nokta-çokgen testi

def bounding_box(points):
    """Noktaları çevreleyen kutu: (xmin, ymin, xmax, ymax)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def point_in_box(point, box):
    """Nokta kutunun içinde mi? (hızlı ön eleme testi)"""
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def point_in_ring_even_odd(point, ring):
    """Çift-tek kuralı: noktadan sağa doğru ışın gönderilir, kestiği kenar sayısı tekse içeridedir."""
    x, y = point
    inside = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y):
            x_cross = xi + (y - yi) * (xj - xi) / (yj - yi)
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def point_in_polygon(point, rings, box=None):
    """Önce kutu testi, sonra çift-tek testi.

    rings: halka listesi (dış sınır + delikler + çoklu parçalar). Çift-tek kuralı
    tüm halkalara birlikte uygulanınca delikler ve çoklu parçalar da doğru sonuç verir.
    """
    if box is None:
        box = bounding_box([p for ring in rings for p in ring])
    if not point_in_box(point, box):
        return False
    inside = False
    for ring in rings:
        if point_in_ring_even_odd(point, ring):
            inside = not inside
    return inside


def find_cell(point, cells, boxes):
    """Noktanın düştüğü Voronoi hücresinin indeksini bulur (bulunamazsa None)."""
    for i, cell in enumerate(cells):
        if len(cell) >= 3 and point_in_polygon(point, [cell], boxes[i]):
            return i
    return None


# ---------------------------------------------------------------- Voronoi (yarı-düzlem kırpma)

def clip_with_halfplane(polygon, mid, normal):
    """Sutherland-Hodgman: çokgenin (p - mid)·normal <= 0 tarafını tutar."""
    def side(p):
        return (p[0] - mid[0]) * normal[0] + (p[1] - mid[1]) * normal[1]

    result = []
    for i in range(len(polygon)):
        cur, prev = polygon[i], polygon[i - 1]
        s_cur, s_prev = side(cur), side(prev)
        if (s_cur <= 0) != (s_prev <= 0):
            t = s_prev / (s_prev - s_cur)
            result.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
        if s_cur <= 0:
            result.append(cur)
    return result


def voronoi_cells(sites, box):
    """Her istasyonun Voronoi hücresini hesaplar.

    Hücre = kutu ∩ (diğer her istasyonla olan dik ortay doğrusunun istasyon tarafı).
    Yarı-düzlemlerin kesişimi dışbükey olduğu için hücreler dışbükey çokgendir.
    """
    xmin, ymin, xmax, ymax = box
    rectangle = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    cells = []
    for i, s in enumerate(sites):
        cell = rectangle
        for j, other in enumerate(sites):
            if i == j or not cell:
                continue
            mid = ((s[0] + other[0]) / 2, (s[1] + other[1]) / 2)
            normal = (other[0] - s[0], other[1] - s[1])
            cell = clip_with_halfplane(cell, mid, normal)
        cells.append(cell)
    return cells


# ---------------------------------------------------------------- Delaunay (Bowyer-Watson)

def circumcircle(a, b, c):
    """Üç noktadan geçen çemberin merkezi ve yarıçapı (doğrusal ise None)."""
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-12:
        return None
    a2 = a[0] ** 2 + a[1] ** 2
    b2 = b[0] ** 2 + b[1] ** 2
    c2 = c[0] ** 2 + c[1] ** 2
    ux = (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d
    uy = (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d
    return (ux, uy), distance((ux, uy), a)


def delaunay_triangulation(points):
    """Bowyer-Watson algoritması ile Delaunay üçgenlemesi.

    1) Tüm noktaları içine alan dev bir "süper üçgen" ile başla.
    2) Her yeni nokta için çevrel çemberi noktayı içeren ("kötü") üçgenleri sil.
    3) Oluşan boşluğun sınır kenarlarını yeni noktaya bağla.
    4) Sonunda süper üçgenin köşelerine dokunan üçgenleri at.
    Döndürür: nokta indekslerinden oluşan üçgen listesi.
    """
    pts = [tuple(p) for p in points]
    n = len(pts)
    if n < 3:
        return []
    xmin, ymin, xmax, ymax = bounding_box(pts)
    size = max(xmax - xmin, ymax - ymin) * 1000
    mx, my = (xmin + xmax) / 2, (ymin + ymax) / 2
    pts += [(mx - size, my - size), (mx, my + size), (mx + size, my - size)]

    circles = {}

    def circle_of(tri):
        if tri not in circles:
            circles[tri] = circumcircle(pts[tri[0]], pts[tri[1]], pts[tri[2]])
        return circles[tri]

    triangles = {(n, n + 1, n + 2)}
    for i in range(n):
        p = pts[i]
        bad = []
        for tri in triangles:
            circle = circle_of(tri)
            if circle is None or distance(circle[0], p) < circle[1]:
                bad.append(tri)

        edge_count = {}
        for tri in bad:
            for e in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = tuple(sorted(e))
                edge_count[key] = edge_count.get(key, 0) + 1

        for tri in bad:
            triangles.discard(tri)
        for (a, b), count in edge_count.items():
            if count == 1:
                triangles.add((a, b, i))

    return [tri for tri in triangles if max(tri) < n]


def delaunay_edges(triangles):
    """Üçgenlerden tekrarsız kenar listesi çıkarır (çizim için)."""
    edges = set()
    for a, b, c in triangles:
        for e in ((a, b), (b, c), (c, a)):
            edges.add(tuple(sorted(e)))
    return sorted(edges)


def voronoi_vertices(points, triangles):
    """Voronoi köşeleri = Delaunay üçgenlerinin çevrel çember merkezleri."""
    vertices = []
    for a, b, c in triangles:
        circle = circumcircle(points[a], points[b], points[c])
        if circle is not None:
            vertices.append(circle[0])
    return vertices


# ---------------------------------------------------------------- en büyük boş daire

def largest_empty_circle(candidates, sites):
    """Adaylar içinden en yakın istasyona uzaklığı en büyük olanı seçer.

    Seçilen nokta, içinde hiç istasyon olmayan en büyük dairenin merkezidir.
    Döndürür: (merkez, yarıçap).
    """
    best, best_radius = None, -1.0
    for c in candidates:
        radius = min(distance(c, s) for s in sites)
        if radius > best_radius:
            best, best_radius = c, radius
    return best, best_radius
