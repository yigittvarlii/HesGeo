"""Kadıköy ambulans rota ve kapsama simülatörü - Streamlit arayüzü.

Çalıştırma:  streamlit run app.py
"""
import time

import folium
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
from scipy.spatial import Delaunay
from shapely.geometry import Point, Polygon
from streamlit_folium import st_folium

import algorithms
import coverage
import data
import geometry
from algorithms import INF

st.set_page_config(page_title="Kadıköy Ambulans Simülatörü", layout="wide")

CELL_COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46f0f0",
               "#f032e6", "#bcf60c", "#008080", "#9a6324", "#800000", "#808000"]


# ------------------------------------------------------------------ veri hazırlığı

def boundary_rings(boundary, proj):
    """Shapely sınır geometrisini (x, y) halka listesine çevirir."""
    polygons = [boundary] if boundary.geom_type == "Polygon" else list(boundary.geoms)
    rings = []
    for poly in polygons:
        rings.append([proj.to_xy(lat, lon) for lon, lat in poly.exterior.coords])
        for hole in poly.interiors:
            rings.append([proj.to_xy(lat, lon) for lon, lat in hole.coords])
    return rings


@st.cache_resource(show_spinner="Veri yükleniyor (ilk çalıştırmada OSM'den indirilir)...")
def load_data():
    """Veriyi bir kez yükler ve sık kullanılan dizileri hazırlar."""
    graph, stations, boundary, calls = data.load_all()
    center = boundary.centroid
    proj = geometry.Projection(center.y, center.x)

    node_ids = list(graph.nodes)
    node_xy = np.array([proj.to_xy(graph.nodes[n]["lat"], graph.nodes[n]["lon"]) for n in node_ids])
    xy = {n: (node_xy[i, 0], node_xy[i, 1]) for i, n in enumerate(node_ids)}

    # Yol kapatma için tüm kenarları küçük doğru parçalarına ayırıyoruz
    seg_start, seg_end, seg_edge = [], [], []
    for u, v, d in graph.edges(data=True):
        pts = [proj.to_xy(lat, lon) for lat, lon in d["coords"]]
        for a, b in zip(pts[:-1], pts[1:]):
            seg_start.append(a)
            seg_end.append(b)
            seg_edge.append((u, v))

    max_speed = max(d["length"] / d["travel_time"]
                    for _, _, d in graph.edges(data=True) if d["travel_time"] > 0)

    for s in stations:
        s["node"] = node_ids[geometry.nearest_point_index(proj.to_xy(s["lat"], s["lon"]), node_xy)]

    rings = boundary_rings(boundary, proj)
    return {
        "graph": graph, "stations": stations, "boundary": boundary, "calls": calls,
        "proj": proj, "center": (center.y, center.x),
        "node_ids": node_ids, "node_xy": node_xy, "xy": xy,
        "seg_start": np.array(seg_start), "seg_end": np.array(seg_end), "seg_edge": seg_edge,
        "max_speed": max_speed, "rings": rings,
        "box": geometry.bounding_box([p for r in rings for p in r]),
    }


D = load_data()
PROJ = D["proj"]


@st.cache_resource(max_entries=4)
def get_adjacency(closed_key):
    """Kapalı yollara göre komşuluk listesi (aynı kapalı yol kümesi için önbellekten)."""
    return algorithms.build_adjacency(D["graph"], closed_key)


@st.cache_resource(max_entries=4)
def get_tables(closed_key, station_nodes):
    """Her istasyondan tüm düğümlere süre/uzunluk tabloları (önbellekli)."""
    return coverage.compute_station_tables(get_adjacency(closed_key), station_nodes)


def init_state():
    """Oturum değişkenlerine başlangıç değerlerini verir."""
    defaults = {"call": None, "closed": [], "added": [], "last_click": None,
                "compare": None, "message": None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def handle_click(lat, lon, mode):
    """Harita tıklamasını işler: çağrı oluşturur ya da en yakın yolu kapatır."""
    p = PROJ.to_xy(lat, lon)
    if mode == "Acil çağrı oluştur":
        node = D["node_ids"][geometry.nearest_point_index(p, D["node_xy"])]
        st.session_state.call = {"lat": lat, "lon": lon, "node": node}
        st.session_state.compare = None
    else:
        i, dist = geometry.nearest_segment_index(p, D["seg_start"], D["seg_end"])
        if dist > 60:
            st.session_state.message = f"Tıklanan noktaya 60 m içinde yol yok (en yakın: {dist:.0f} m)."
            return
        edge = tuple(sorted(D["seg_edge"][i]))
        if edge not in st.session_state.closed:
            st.session_state.closed.append(edge)
            name = D["graph"].edges[edge]["name"]
            st.session_state.message = f"Yol kapatıldı: {name}"
        st.session_state.compare = None


def route_coords(path):
    """Rotadaki düğümleri, kenar geometrilerini takip eden (enlem, boylam) listesine çevirir."""
    graph = D["graph"]
    coords = []
    for u, v in zip(path[:-1], path[1:]):
        d = graph[u][v]
        seg = d["coords"] if d["start"] == u else d["coords"][::-1]
        coords.extend(seg if not coords else seg[1:])
    return coords


def clip_cell_to_boundary(cell):
    """Voronoi hücresini ilçe sınırıyla keser (sadece çizim için shapely kullanılır)."""
    if len(cell) < 3:
        return []
    latlon = [PROJ.to_latlon(x, y) for x, y in cell]
    clipped = Polygon([(lon, lat) for lat, lon in latlon]).intersection(D["boundary"])
    if clipped.is_empty:
        return []
    parts = [clipped] if clipped.geom_type == "Polygon" else [
        g for g in getattr(clipped, "geoms", []) if g.geom_type == "Polygon"]
    return [[(lat, lon) for lon, lat in part.exterior.coords] for part in parts]


def compare_algorithms(adj, source, target, closed):
    """Üç algoritmayı aynı çağrı için çalıştırır, networkx ile doğrulama satırı ekler."""
    rows = []
    for name in algorithms.ALGORITHMS:
        r = algorithms.run_algorithm(name, adj, source, target, D["xy"], D["max_speed"])
        rows.append({"Algoritma": name, "Çalışma süresi (ms)": round(r["runtime_ms"], 2),
                     "Gezilen düğüm": r["visited"], "Rota uzunluğu (m)": round(r["length_m"]),
                     "Sürüş süresi (dk)": round(r["time_sec"] / 60, 2),
                     "Kavşak sayısı": len(r["path"]) - 1 if r["path"] else None})

    graph = D["graph"].copy()
    graph.remove_edges_from(closed)
    start = time.perf_counter()
    try:
        path = nx.dijkstra_path(graph, source, target, weight="travel_time")
        runtime = (time.perf_counter() - start) * 1000
        t, length = algorithms.path_metrics(adj, path)
        rows.append({"Algoritma": "networkx (doğrulama)", "Çalışma süresi (ms)": round(runtime, 2),
                     "Gezilen düğüm": None, "Rota uzunluğu (m)": round(length),
                     "Sürüş süresi (dk)": round(t / 60, 2), "Kavşak sayısı": len(path) - 1})
    except nx.NetworkXNoPath:
        pass
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ arayüz

init_state()
st.markdown("<style>[data-testid='stMetricValue'] {font-size: 1.5rem;}</style>", unsafe_allow_html=True)
st.title("🚑 Kadıköy Ambulans Rota ve Kapsama Simülatörü")
st.caption("GEO 444 Hesaplamalı Geometri • Haritaya tıklayarak acil çağrı oluşturun veya yol kapatın.")

with st.sidebar:
    st.header("Ayarlar")
    mode = st.radio("Haritaya tıklayınca", ["Acil çağrı oluştur", "Yol kapat"])
    algorithm = st.selectbox("Rota algoritması", algorithms.ALGORITHMS)
    n_calls = st.slider("Rastgele çağrı sayısı", 100, 1000, 500, 50)
    threshold_min = st.slider("Kapsama eşiği (dk)", 0.5, 20.0, 8.0, 0.5)
    traffic = st.slider("Trafik katsayısı (süre çarpanı)", 1.0, 5.0, 1.0, 0.5,
                        help="OSM hızları serbest akış hızıdır. 2.0 = tüm yolculuklar iki kat uzun sürer.")

    st.subheader("Katmanlar")
    show_voronoi = st.checkbox("Voronoi diyagramı", True)
    show_delaunay = st.checkbox("Delaunay üçgenlemesi", False)
    show_calls = st.checkbox("Çağrılar (kapsama renkleri)", True)
    show_suggestion = st.checkbox("Yeni istasyon önerisi", True)

    st.subheader("Sıfırlama")
    if st.button("Çağrıyı temizle"):
        st.session_state.call = None
        st.session_state.compare = None
    if st.button(f"Kapalı yolları aç ({len(st.session_state.closed)})"):
        st.session_state.closed = []
        st.session_state.compare = None
    if st.button(f"Eklenen istasyonları sil ({len(st.session_state.added)})"):
        st.session_state.added = []

# --- temel hesaplar
stations = D["stations"] + st.session_state.added
station_nodes = tuple(s["node"] for s in stations)
closed_key = tuple(sorted(st.session_state.closed))
adj = get_adjacency(closed_key)
tables = get_tables(closed_key, station_nodes)

sites = [PROJ.to_xy(s["lat"], s["lon"]) for s in stations]
bx = D["box"]
cells = geometry.voronoi_cells(sites, (bx[0] - 1000, bx[1] - 1000, bx[2] + 1000, bx[3] + 1000))
triangles = geometry.delaunay_triangulation(sites)

calls = D["calls"][:n_calls]
call_nodes = [c["node"] for c in calls]
calls_xy = [PROJ.to_xy(c["lat"], c["lon"]) for c in calls]

threshold_raw = threshold_min * 60 / traffic   # tablolar serbest akış süresi tutuyor
cov = coverage.coverage_stats(call_nodes, tables, threshold_raw)
node_cov = coverage.node_coverage_percent(D["node_ids"], tables, threshold_raw)
vor_cmp = coverage.compare_voronoi_network(calls_xy, call_nodes, cells, tables)

# --- yeni istasyon önerisi: ilçe içindeki Voronoi köşeleri arasından en büyük boş daire
candidates = [v for v in geometry.voronoi_vertices(sites, triangles)
              if geometry.point_in_polygon(v, D["rings"], D["box"])]
suggestion = None
if candidates:
    center_xy, radius = geometry.largest_empty_circle(candidates, sites)
    new_node = D["node_ids"][geometry.nearest_point_index(center_xy, D["node_xy"])]
    new_times, _ = algorithms.dijkstra_all(adj, new_node)
    suggestion = {"latlon": PROJ.to_latlon(*center_xy), "radius": radius, "node": new_node,
                  "mean_after": coverage.mean_time_with_new_station(call_nodes, tables, new_times)}

# --- aktif çağrı için rota
call = st.session_state.call
route, station_times = None, []
if call:
    station_times = [tables[i][0].get(call["node"], INF) for i in range(len(stations))]
    best_i = int(np.argmin(station_times))
    if station_times[best_i] < INF:
        route = algorithms.run_algorithm(algorithm, adj, stations[best_i]["node"], call["node"],
                                         D["xy"], D["max_speed"])
        route["station"] = best_i

if st.session_state.message:
    st.info(st.session_state.message)
    st.session_state.message = None

# ------------------------------------------------------------------ harita

m = folium.Map(location=D["center"], zoom_start=13, tiles="OpenStreetMap")
for ring in D["rings"]:
    folium.PolyLine([PROJ.to_latlon(x, y) for x, y in ring], color="#333", weight=2).add_to(m)

# Temel harita hiç değişmez; değişen her şey ayrı katman olarak eklenir.
# Böylece harita yeniden kurulmaz ve yakınlaştırma/konum korunur.
layer = folium.FeatureGroup("Katmanlar")

if show_voronoi:
    for i, cell in enumerate(cells):
        for part in clip_cell_to_boundary(cell):
            color = CELL_COLORS[i % len(CELL_COLORS)]
            folium.Polygon(part, color=color, weight=1.5, fill=True, fill_color=color,
                           fill_opacity=0.07, tooltip=stations[i]["name"]).add_to(layer)

if show_delaunay:
    for a, b in geometry.delaunay_edges(triangles):
        folium.PolyLine([(stations[a]["lat"], stations[a]["lon"]), (stations[b]["lat"], stations[b]["lon"])],
                        color="#555", weight=1.5, dash_array="5,5").add_to(layer)

if show_calls:
    for c, ok, t in zip(calls, cov["covered"], cov["times"]):
        color = "#2ca02c" if ok else "#d62728"
        folium.CircleMarker((c["lat"], c["lon"]), radius=3, color=color, fill=True, fill_opacity=0.8,
                            weight=0, tooltip=f"{t * traffic / 60:.1f} dk").add_to(layer)

for (u, v) in st.session_state.closed:
    folium.PolyLine(D["graph"][u][v]["coords"], color="black", weight=6, dash_array="4,6",
                    tooltip="Kapalı yol: " + D["graph"][u][v]["name"]).add_to(layer)

for i, s in enumerate(stations):
    is_added = i >= len(D["stations"])
    folium.Marker((s["lat"], s["lon"]), tooltip=f"{s['name']} ({s['kind']})",
                  icon=folium.Icon(color="purple" if is_added else "blue", icon="plus-sign")).add_to(layer)

if show_suggestion and suggestion:
    folium.Circle(suggestion["latlon"], radius=suggestion["radius"], color="purple", weight=2,
                  dash_array="6,6", fill=False).add_to(layer)
    folium.Marker(suggestion["latlon"], tooltip="Önerilen yeni istasyon (en büyük boş daire merkezi)",
                  icon=folium.Icon(color="purple", icon="star")).add_to(layer)

if call:
    folium.Marker((call["lat"], call["lon"]), tooltip="Acil çağrı",
                  icon=folium.Icon(color="red", icon="exclamation-sign")).add_to(layer)
    if route and route["path"]:
        folium.PolyLine(route_coords(route["path"]), color="#1f77b4", weight=6, opacity=0.85,
                        tooltip=f"{algorithm} rotası").add_to(layer)

map_col, info_col = st.columns([1.2, 1])
with map_col:
    out = st_folium(m, key="map", height=650, use_container_width=True,
                    feature_group_to_add=layer, returned_objects=["last_clicked"])
    if out:
        click = out.get("last_clicked")
        if click and click != st.session_state.last_click:
            st.session_state.last_click = click
            handle_click(click["lat"], click["lng"], mode)
            st.rerun()
    st.caption("Mavi: istasyon • Kırmızı ünlem: çağrı • Yeşil/kırmızı nokta: eşik içi/dışı çağrı • "
               "Siyah kesikli: kapalı yol • Mor yıldız: önerilen istasyon")

# ------------------------------------------------------------------ sonuç paneli

with info_col:
    st.subheader("1. Acil çağrı")
    if not call:
        st.write("Bir çağrı oluşturmak için haritaya tıklayın.")
    elif route is None:
        st.error("Bu noktaya hiçbir istasyondan ulaşılamıyor (kapalı yollar ağı bölmüş olabilir).")
    else:
        best = stations[route["station"]]
        st.write(f"En hızlı istasyon: **{best['name']}**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Süre", f"{route['time_sec'] * traffic / 60:.2f} dk")
        c2.metric("Mesafe", f"{route['length_m'] / 1000:.2f} km")
        c3.metric("Gezilen düğüm", route["visited"])
        if algorithm == "BFS":
            st.caption("BFS süreyi değil kavşak sayısını en aza indirir; rota en hızlısı olmayabilir.")

        order = sorted(range(len(stations)), key=lambda i: station_times[i])[:5]
        st.dataframe(pd.DataFrame({
            "İstasyon": [stations[i]["name"] for i in order],
            "Süre (dk)": [round(station_times[i] * traffic / 60, 2) for i in order],
            "Mesafe (km)": [round(tables[i][1].get(call["node"], INF) / 1000, 2) for i in order],
        }), hide_index=True, width="stretch")

        if st.button("Algoritmaları karşılaştır"):
            st.session_state.compare = compare_algorithms(
                adj, best["node"], call["node"], st.session_state.closed)
        if st.session_state.compare is not None:
            st.dataframe(st.session_state.compare, hide_index=True, width="stretch")

    st.subheader("2. Kapsama")
    c1, c2, c3 = st.columns(3)
    c1.metric("Kapsanan çağrı", f"%{cov['percent']:.1f}")
    c2.metric("Ort. müdahale", f"{cov['mean_sec'] * traffic / 60:.2f} dk")
    c3.metric("Kapsanan yol düğümü", f"%{node_cov:.1f}")

    st.subheader("3. Voronoi ve yol ağı")
    c1, c2 = st.columns(2)
    c1.metric("Aynı istasyonu seçme", f"%{vor_cmp['percent']:.1f}")
    c2.metric("Mesafe farkı RMSE", f"{vor_cmp['rmse_m']:.0f} m")
    st.caption("Voronoi kuş uçuşu en yakın istasyonu verir; yol ağı ise gerçek sürüş süresine göre seçer.")

    st.subheader("4. Yeni istasyon önerisi")
    if suggestion:
        before = cov["mean_sec"] * traffic / 60
        after = suggestion["mean_after"] * traffic / 60
        c1, c2, c3 = st.columns(3)
        c1.metric("Boş daire yarıçapı", f"{suggestion['radius']:.0f} m")
        c2.metric("Ort. süre (önce)", f"{before:.2f} dk")
        c3.metric("Ort. süre (sonra)", f"{after:.2f} dk", f"{after - before:+.2f} dk", delta_color="inverse")
        if st.button("Önerilen istasyonu ekle"):
            lat, lon = D["graph"].nodes[suggestion["node"]]["lat"], D["graph"].nodes[suggestion["node"]]["lon"]
            st.session_state.added.append({"name": f"Yeni istasyon {len(st.session_state.added) + 1}",
                                           "kind": "Önerilen", "lat": lat, "lon": lon,
                                           "node": suggestion["node"]})
            st.rerun()
    else:
        st.write("İlçe içinde Voronoi köşesi bulunamadı.")

    with st.expander("Doğrulama (kendi kodumuz ve hazır kütüphaneler)"):
        mine = {tuple(sorted(t)) for t in triangles}
        ref = {tuple(sorted(t)) for t in Delaunay(np.array(sites)).simplices.tolist()}
        st.write(f"Delaunay: bizim {len(mine)} üçgen, scipy {len(ref)} üçgen, ortak {len(mine & ref)}.")

        boundary_xy = Polygon(D["rings"][0])
        sample = calls_xy[:300] + [(x + 3000, y) for x, y in calls_xy[:300]]
        agree = sum(geometry.point_in_polygon(p, D["rings"], D["box"]) == boundary_xy.contains(Point(p))
                    for p in sample)
        st.write(f"Nokta-çokgen (ilçe sınırı): {len(sample)} noktanın {agree} tanesinde shapely ile aynı sonuç.")

        nearest_ok = sum(
            ch == min(range(len(sites)), key=lambda k: geometry.distance(p, sites[k]))
            for p, ch in zip(calls_xy, vor_cmp["voronoi_choice"]))
        st.write(f"Voronoi hücresi = kuş uçuşu en yakın istasyon: {nearest_ok} / {len(calls_xy)} çağrı.")
        st.write("Dijkstra / A* doğrulaması için karşılaştırma tablosundaki networkx satırına bakın.")
