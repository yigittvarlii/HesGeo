"""Veri indirme, kaydetme ve yükleme işlemleri.

İlk çalıştırmada OpenStreetMap'ten veri indirilir ve data/ klasörüne kaydedilir.
Sonraki çalıştırmalarda dosyalardan okunur, tekrar indirme yapılmaz.
"""
import json
import math
import os
import random

import networkx as nx
import osmnx as ox
from shapely.geometry import LineString, mapping, shape

PLACE = "Kadıköy, Istanbul, Turkey"
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GRAPH_FILE = os.path.join(DATA_DIR, "kadikoy_drive.graphml")
STATIONS_FILE = os.path.join(DATA_DIR, "stations.json")
BOUNDARY_FILE = os.path.join(DATA_DIR, "boundary.geojson")
CALLS_FILE = os.path.join(DATA_DIR, "calls.json")

MAX_CALLS = 1000          # kaydırıcının üst sınırı kadar çağrı üretilir
SEED = 42                 # sabit tohum: her çalıştırmada aynı çağrılar
MIN_STATION_GAP = 150     # bu mesafeden (m) yakın iki tesis tek sayılır

ox.settings.cache_folder = os.path.join(DATA_DIR, "osm_cache")


def haversine(lat1, lon1, lat2, lon2):
    """İki enlem/boylam noktası arasındaki büyük daire mesafesi (metre)."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def load_boundary():
    """İlçe sınırı poligonunu indirir (ya da dosyadan okur)."""
    if os.path.exists(BOUNDARY_FILE):
        with open(BOUNDARY_FILE, encoding="utf-8") as f:
            return shape(json.load(f))
    gdf = ox.geocode_to_gdf(PLACE)
    boundary = gdf.geometry.iloc[0]
    with open(BOUNDARY_FILE, "w", encoding="utf-8") as f:
        json.dump(mapping(boundary), f)
    return boundary


def load_raw_graph():
    """Sürüş yol ağını indirir, kenarlara hız ve süre ekler, graphml olarak kaydeder."""
    if os.path.exists(GRAPH_FILE):
        return ox.load_graphml(GRAPH_FILE)
    graph = ox.graph_from_place(PLACE, network_type="drive")
    graph = ox.routing.add_edge_speeds(graph)
    graph = ox.routing.add_edge_travel_times(graph)
    ox.save_graphml(graph, GRAPH_FILE)
    return graph


def to_simple_graph(multi_graph):
    """osmnx'in yönlü çoklu grafını yönsüz basit grafa çevirir.

    Ambulanslar acil durumda tek yönlü yollarda da ilerleyebildiği için grafı
    yönsüz kabul ediyoruz. Paralel kenarlardan en hızlısı tutulur.
    Her kenarda: travel_time (sn), length (m), coords (çizim için nokta listesi),
    start (coords listesinin hangi düğümden başladığı) ve name bilgisi bulunur.
    """
    graph = nx.Graph()
    for node, d in multi_graph.nodes(data=True):
        graph.add_node(node, lat=float(d["y"]), lon=float(d["x"]))

    for u, v, d in multi_graph.edges(data=True):
        if u == v:
            continue
        travel_time = float(d["travel_time"])
        if graph.has_edge(u, v) and graph[u][v]["travel_time"] <= travel_time:
            continue
        if "geometry" in d:
            coords = [(lat, lon) for lon, lat in d["geometry"].coords]
        else:
            coords = [(graph.nodes[u]["lat"], graph.nodes[u]["lon"]),
                      (graph.nodes[v]["lat"], graph.nodes[v]["lon"])]
        name = d.get("name", "İsimsiz yol")
        if isinstance(name, list):
            name = ", ".join(name)
        graph.add_edge(u, v, travel_time=travel_time, length=float(d["length"]),
                       coords=coords, start=u, name=str(name))
    return graph


def remove_close_duplicates(points, min_gap):
    """Birbirine çok yakın tesisleri (aynı hastanenin bina ve nokta kaydı gibi) teke indirir."""
    result = []
    for p in points:
        if all(haversine(p["lat"], p["lon"], q["lat"], q["lon"]) >= min_gap for q in result):
            result.append(p)
    return result


def load_stations(boundary):
    """Ambulans istasyonlarını indirir; 3'ten az ise hastaneleri istasyon olarak kullanır."""
    if os.path.exists(STATIONS_FILE):
        with open(STATIONS_FILE, encoding="utf-8") as f:
            return json.load(f)

    tags = {"amenity": ["hospital", "ambulance_station"], "emergency": "ambulance_station"}
    gdf = ox.features_from_place(PLACE, tags)

    ambulances, hospitals = [], []
    for _, row in gdf.iterrows():
        point = row.geometry.representative_point()
        if not boundary.contains(point):
            continue
        name = row.get("name")
        if not isinstance(name, str):
            name = "İsimsiz tesis"
        item = {"name": name, "lat": point.y, "lon": point.x}
        if row.get("amenity") == "ambulance_station" or row.get("emergency") == "ambulance_station":
            ambulances.append(dict(item, kind="Ambulans istasyonu"))
        elif row.get("amenity") == "hospital":
            hospitals.append(dict(item, kind="Hastane"))

    ambulances = remove_close_duplicates(ambulances, MIN_STATION_GAP)
    hospitals = remove_close_duplicates(hospitals, MIN_STATION_GAP)
    stations = ambulances if len(ambulances) >= 3 else hospitals
    if len(stations) < 3:
        stations = remove_close_duplicates(ambulances + hospitals, MIN_STATION_GAP)

    with open(STATIONS_FILE, "w", encoding="utf-8") as f:
        json.dump(stations, f, ensure_ascii=False, indent=1)
    return stations


def generate_calls(graph, count=MAX_CALLS, seed=SEED):
    """Yol ağı üzerinde rastgele çağrı noktaları üretir.

    Kenar, uzunluğuyla orantılı olasılıkla seçilir; kenar üzerinde rastgele bir
    konum alınır ve çağrı kenarın yakın ucundaki düğüme bağlanır.
    """
    rng = random.Random(seed)
    edges = list(graph.edges(data=True))
    weights = [d["length"] for _, _, d in edges]
    chosen = rng.choices(edges, weights=weights, k=count)

    calls = []
    for u, v, d in chosen:
        t = rng.random()
        line = LineString([(lon, lat) for lat, lon in d["coords"]])
        p = line.interpolate(t, normalized=True)
        start = d["start"]
        end = v if start == u else u
        node = start if t < 0.5 else end
        calls.append({"lat": p.y, "lon": p.x, "node": node})
    return calls


def load_calls(graph):
    """Çağrıları dosyadan okur, yoksa üretip kaydeder."""
    if os.path.exists(CALLS_FILE):
        with open(CALLS_FILE, encoding="utf-8") as f:
            return json.load(f)
    calls = generate_calls(graph)
    with open(CALLS_FILE, "w", encoding="utf-8") as f:
        json.dump(calls, f)
    return calls


def load_all():
    """Tüm veriyi yükler: (yol grafı, istasyonlar, ilçe sınırı, çağrılar)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    boundary = load_boundary()
    graph = to_simple_graph(load_raw_graph())
    stations = load_stations(boundary)
    calls = load_calls(graph)
    return graph, stations, boundary, calls


if __name__ == "__main__":
    g, s, b, c = load_all()
    print("Düğüm:", g.number_of_nodes(), "Kenar:", g.number_of_edges())
    print("İstasyon sayısı:", len(s), "türü:", s[0]["kind"] if s else "-")
    print("Sınır tipi:", b.geom_type, "Çağrı:", len(c))
