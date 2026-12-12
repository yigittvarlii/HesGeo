"""Kapsama analizi, Voronoi-yol ağı karşılaştırması ve yeni istasyon önerisi."""
import math

from algorithms import INF, dijkstra_all
from geometry import bounding_box, find_cell


def compute_station_tables(adj, station_nodes):
    """Her istasyondan tüm düğümlere (süre, uzunluk) tablolarını hesaplar."""
    return [dijkstra_all(adj, node) for node in station_nodes]


def best_station(node, tables):
    """Yol ağına göre düğüme en hızlı ulaşan istasyonun indeksi ve süresi (sn)."""
    best_i, best_time = None, INF
    for i, (times, _) in enumerate(tables):
        t = times.get(node, INF)
        if t < best_time:
            best_i, best_time = i, t
    return best_i, best_time


def coverage_stats(call_nodes, tables, threshold_sec):
    """Her çağrı için müdahale süresi; eşik içinde kalan yüzde ve ortalama süre."""
    times = [best_station(node, tables)[1] for node in call_nodes]
    covered = [t <= threshold_sec for t in times]
    reachable = [t for t in times if t < INF]
    percent = 100.0 * sum(covered) / len(times) if times else 0.0
    mean_sec = sum(reachable) / len(reachable) if reachable else INF
    return {"times": times, "covered": covered, "percent": percent, "mean_sec": mean_sec}


def node_coverage_percent(nodes, tables, threshold_sec):
    """Yol ağı düğümlerinin yüzde kaçına eşik süre içinde ulaşılabildiği."""
    covered = sum(1 for n in nodes if best_station(n, tables)[1] <= threshold_sec)
    return 100.0 * covered / len(nodes)


def compare_voronoi_network(calls_xy, call_nodes, cells, tables):
    """Voronoi'ye göre (kuş uçuşu) ve yol ağına göre en yakın istasyonu karşılaştırır.

    Uyuşma yüzdesi: iki yöntemin aynı istasyonu seçtiği çağrıların oranı.
    RMSE: Voronoi istasyonuna ulaşım süresi ile ağdaki en hızlı istasyona
    ulaşım süresi arasındaki farkın karekök ortalama karesi (saniye).
    """
    boxes = [bounding_box(c) if c else (0, 0, 0, 0) for c in cells]
    matches, total, squared = 0, 0, []
    voronoi_choice = []
    for p, node in zip(calls_xy, call_nodes):
        cell_i = find_cell(p, cells, boxes)
        net_i, _ = best_station(node, tables)
        voronoi_choice.append(cell_i)
        if cell_i is None or net_i is None:
            continue
        total += 1
        if cell_i == net_i:
            matches += 1
        t_voronoi = tables[cell_i][0].get(node)
        t_network = tables[net_i][0].get(node)
        if t_voronoi is not None and t_network is not None:
            squared.append((t_voronoi - t_network) ** 2)
    percent = 100.0 * matches / total if total else 0.0
    rmse = math.sqrt(sum(squared) / len(squared)) if squared else 0.0
    return {"percent": percent, "rmse_sec": rmse, "count": total, "voronoi_choice": voronoi_choice}


def mean_time_with_new_station(call_nodes, tables, new_times):
    """Yeni istasyon eklenince çağrıların ortalama müdahale süresi (sn)."""
    times = []
    for node in call_nodes:
        t = min(best_station(node, tables)[1], new_times.get(node, INF))
        if t < INF:
            times.append(t)
    return sum(times) / len(times) if times else INF
