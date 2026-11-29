"""En kısa yol algoritmaları: Dijkstra, A* ve BFS (kendi yazdığımız sürümler).

Graf, komşuluk listesi olarak tutulur:
    adj[node] = [(komşu, süre_sn, uzunluk_m), ...]
"""
import heapq
import math
import time
from collections import deque

INF = float("inf")
ALGORITHMS = ["Dijkstra", "A*", "BFS"]


def build_adjacency(graph, closed_edges=()):
    """networkx grafından komşuluk listesi oluşturur; kapatılan yolları atlar."""
    closed = {frozenset(e) for e in closed_edges}
    adj = {node: [] for node in graph.nodes}
    for u, v, d in graph.edges(data=True):
        if frozenset((u, v)) in closed:
            continue
        adj[u].append((v, d["travel_time"], d["length"]))
        adj[v].append((u, d["travel_time"], d["length"]))
    return adj


def reconstruct_path(parent, target):
    """Ebeveyn sözlüğünü hedeften geriye izleyerek rotayı çıkarır."""
    path = []
    node = target
    while node is not None:
        path.append(node)
        node = parent[node]
    path.reverse()
    return path


def path_metrics(adj, path):
    """Rotanın toplam süresini (sn) ve uzunluğunu (m) hesaplar."""
    total_time, total_length = 0.0, 0.0
    for u, v in zip(path[:-1], path[1:]):
        t, length = min((t, l) for (w, t, l) in adj[u] if w == v)
        total_time += t
        total_length += length
    return total_time, total_length


def dijkstra(adj, source, target):
    """Dijkstra: öncelik kuyruğundan her seferinde en kısa süreli düğümü çıkarır.

    Döndürür: (rota, gezilen düğüm sayısı). Hedefe ulaşılamazsa rota None olur.
    """
    dist = {source: 0.0}
    parent = {source: None}
    visited = set()
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        if u == target:
            return reconstruct_path(parent, target), len(visited)
        for v, t, _ in adj[u]:
            new_d = d + t
            if new_d < dist.get(v, INF):
                dist[v] = new_d
                parent[v] = u
                heapq.heappush(heap, (new_d, v))
    return None, len(visited)


def astar(adj, source, target, xy, max_speed):
    """A*: Dijkstra'ya hedefe kalan süre tahmini (sezgisel) ekler.

    Sezgisel = kuş uçuşu mesafe / graftaki en yüksek hız. Gerçek süreyi hiçbir
    zaman aşmadığı için (kabul edilebilir) bulunan rota yine en kısadır.
    """
    tx, ty = xy[target]

    def heuristic(node):
        x, y = xy[node]
        return math.hypot(x - tx, y - ty) / max_speed

    g = {source: 0.0}
    parent = {source: None}
    visited = set()
    heap = [(heuristic(source), source)]
    while heap:
        _, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        if u == target:
            return reconstruct_path(parent, target), len(visited)
        for v, t, _ in adj[u]:
            new_g = g[u] + t
            if new_g < g.get(v, INF):
                g[v] = new_g
                parent[v] = u
                heapq.heappush(heap, (new_g + heuristic(v), v))
    return None, len(visited)


def bfs(adj, source, target):
    """BFS: kenar ağırlıklarını yok sayar, en az kavşaktan geçen rotayı bulur."""
    parent = {source: None}
    queue = deque([source])
    visited_count = 0
    while queue:
        u = queue.popleft()
        visited_count += 1
        if u == target:
            return reconstruct_path(parent, target), visited_count
        for v, _, _ in adj[u]:
            if v not in parent:
                parent[v] = u
                queue.append(v)
    return None, visited_count


def run_algorithm(name, adj, source, target, xy, max_speed):
    """Seçilen algoritmayı çalıştırır, süresini ölçer ve sonuçları sözlük olarak döndürür."""
    start = time.perf_counter()
    if name == "Dijkstra":
        path, visited = dijkstra(adj, source, target)
    elif name == "A*":
        path, visited = astar(adj, source, target, xy, max_speed)
    else:
        path, visited = bfs(adj, source, target)
    runtime_ms = (time.perf_counter() - start) * 1000

    if path is None:
        return {"algorithm": name, "path": None, "time_sec": INF, "length_m": INF,
                "visited": visited, "runtime_ms": runtime_ms}
    total_time, total_length = path_metrics(adj, path)
    return {"algorithm": name, "path": path, "time_sec": total_time, "length_m": total_length,
            "visited": visited, "runtime_ms": runtime_ms}


def dijkstra_all(adj, source):
    """Tek kaynaktan tüm düğümlere Dijkstra.

    Döndürür: (süre sözlüğü, uzunluk sözlüğü). Uzunluk, en hızlı rotanın uzunluğudur.
    """
    times = {source: 0.0}
    lengths = {source: 0.0}
    visited = set()
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            continue
        visited.add(u)
        for v, t, length in adj[u]:
            new_d = d + t
            if new_d < times.get(v, INF):
                times[v] = new_d
                lengths[v] = lengths[u] + length
                heapq.heappush(heap, (new_d, v))
    return times, lengths
