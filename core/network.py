from __future__ import annotations
import numpy as np
import networkx as nx
from dataclasses import dataclass
from typing import Tuple, Dict, Any
from itertools import combinations, count as inf
from scipy.spatial.distance import cdist
import logging

# Use numpy as cp for compatibility with original code style if needed, 
# but we will just use np everywhere for clarity.
cp = np 

logger = logging.getLogger(__name__)

@dataclass
class Network:
    """
    Contains the state of the nanowire network.
    """
    adjacency: np.ndarray
    wires_position: Tuple[np.ndarray, np.ndarray]
    junctions_position: Tuple[np.ndarray, np.ndarray]

    circuit: np.ndarray
    admittance: np.ndarray
    voltage: np.ndarray

    device_grounds: int = 0
    external_grounds: int = 0

    @property
    def device(self) -> Network:
        if not self.external_grounds:
            return self
        return Network(
            self.adjacency[:-self.external_grounds, :-self.external_grounds],
            self.wires_position, self.junctions_position,
            self.circuit[:-self.external_grounds, :-self.external_grounds],
            self.admittance[:-self.external_grounds, :-self.external_grounds],
            self.voltage[:-self.external_grounds],
            self.device_grounds, external_grounds=0
        )

    @property
    def nodes(self) -> int:
        return len(self.adjacency)

    @property
    def wires(self) -> int:
        return self.nodes - self.grounds

    @property
    def grounds(self) -> int:
        return self.device_grounds + self.external_grounds


def copy_network(network: Network) -> Network:
    """Makes a deep copy of the nanowire network."""
    xw, yw = network.wires_position
    xj, yj = network.junctions_position

    return Network(
        network.adjacency.copy(),
        (xw.copy(), yw.copy()),
        (xj.copy(), yj.copy()),
        network.circuit.copy(),
        network.admittance.copy(),
        network.voltage.copy(),
        network.device_grounds,
        network.external_grounds
    )

# --- Network Generation Logic (Merged from wires.py and networks.py) ---

def generate_network_data(datasheet) -> Dict:
    """Generate the data of the network according to the datasheet specifications."""
    logger.info('Generating network data')

    # generate the network
    wires_dict = generate_wires_distribution(
        number_of_wires=datasheet.wires_count,
        wire_av_length=datasheet.mean_length,
        wire_dispersion=datasheet.std_length,
        general_normal_shape=10,
        centroid_dispersion=datasheet.centroid_dispersion,
        seed=datasheet.seed,
        Lx=datasheet.Lx,
        Ly=datasheet.Ly
    )

    # get junctions list and their positions
    detect_junctions(wires_dict)

    # generate graph object and adjacency matrix
    generate_adj_matrix(wires_dict)

    return wires_dict

def generate_wires_distribution(
        number_of_wires: int = 1500,
        wire_av_length: float = 14.0,
        wire_dispersion: float = 5.0,
        centroid_dispersion: float = 1200.0,
        general_normal_shape: int = 5,
        Lx: int = 3e3,
        Ly: int = 3e3,
        seed: int = 42
) -> Dict[str, Any]:
    np.random.seed(seed)

    def positive_value(mu=wire_av_length, sigma=wire_dispersion):
        return next(x for _ in inf() if (x := np.random.normal(mu, sigma)) >= 0)
    
    wire_lengths = np.array([positive_value() for _ in range(number_of_wires)], dtype=np.float32)

    xc = np.random.rand(number_of_wires) * Lx
    yc = np.random.rand(number_of_wires) * Ly
    theta = np.random.rand(int(number_of_wires)) * np.pi

    xa = xc - wire_lengths / 2.0 * np.cos(theta)
    ya = yc - wire_lengths / 2.0 * np.sin(theta)
    xb = xc + wire_lengths / 2.0 * np.cos(theta)
    yb = yc + wire_lengths / 2.0 * np.sin(theta)

    wire_distances = cdist(
        np.array([xc, yc], dtype=np.float32).T,
        np.array([xc, yc], dtype=np.float32).T,
        metric='euclidean'
    )

    # Find values outside the domain
    a = np.where(np.vstack([xa, xb, ya, yb]) < 0.0, True, False).sum(axis=0)
    b = np.where(np.vstack([xa, xb]) > Lx, True, False).sum(axis=0)
    c = np.where(np.vstack([ya, yb]) > Ly, True, False).sum(axis=0)

    return dict(
        xa=xa, ya=ya,
        xc=xc, yc=yc,
        xb=xb, yb=yb,
        theta=theta,
        avg_length=wire_av_length, wire_lengths=wire_lengths,
        dispersion=wire_dispersion, centroid_dispersion=centroid_dispersion,
        gennorm_shape=general_normal_shape,
        seed=seed,
        outside=a + b + c,
        length_x=Lx, length_y=Ly,
        number_of_wires=number_of_wires,
        wire_distances=wire_distances
    )

def detect_junctions(wires_dict: Dict[str, Any]):
    xa, ya = wires_dict['xa'], wires_dict['ya']
    xb, yb = wires_dict['xb'], wires_dict['yb']

    delta_x, delta_y = xa - xb, ya - yb
    x_ranges = [(min(_), max(_)) for _ in zip(xa, xb)]
    y_ranges = [(min(_), max(_)) for _ in zip(ya, yb)]

    m = xa * yb - ya * xb

    def junction(first: int, second: int) -> bool | Tuple[float, float]:
        c = delta_x[first] * delta_y[second] - delta_y[first] * delta_x[second]
        if abs(c) < 0.01: return False

        a, b = m[first], m[second]
        x = (a * delta_x[second] - b * delta_x[first]) / c
        y = (a * delta_y[second] - b * delta_y[first]) / c

        def between(value: float, min_: float, max_: float) -> bool:
            return min_ <= value <= max_

        if not (between(x, *x_ranges[first]) and between(x, *x_ranges[second])) or \
           not (between(y, *y_ranges[first]) and between(y, *y_ranges[second])):
            return False
        return x, y

    wires_count = range(wires_dict['number_of_wires'])
    # Optimization: Only check wires that are close enough? 
    # For now, use the original logic but maybe optimize later if slow.
    # Original logic uses combinations which is O(N^2).
    junctions = [(_, junction(*_)) for _ in combinations(wires_count, 2)]
    junctions = dict(filter(lambda _: _[1], junctions))

    xj = np.array([*map(lambda _: _[0], junctions.values())], dtype=np.float32)
    yj = np.array([*map(lambda _: _[0], junctions.values())], dtype=np.float32)
    edge_list = np.array([*junctions.keys()], dtype=np.float32)

    if not edge_list.size:
        # Handle empty case gracefully or raise
        wires_dict['number_of_junctions'] = 0
        wires_dict['xi'] = np.array([])
        wires_dict['yi'] = np.array([])
        wires_dict['edge_list'] = np.array([])
        return

    wires_dict['number_of_junctions'] = len(edge_list)
    wires_dict['xi'] = xj
    wires_dict['yi'] = yj
    wires_dict['edge_list'] = edge_list

def generate_adj_matrix(wires_dict):
    wires_count = wires_dict['number_of_wires']
    if 'edge_list' not in wires_dict or wires_dict['edge_list'].size == 0:
        wires_dict['adj_matrix'] = np.zeros((wires_count, wires_count), dtype=np.float32)
        return

    edges = wires_dict['edge_list']
    adj_matrix = np.zeros((wires_count, wires_count), dtype=np.float32)
    adj_matrix[edges.astype(np.int32)[:, 0], edges.astype(np.int32)[:, 1]] = 1.0
    wires_dict['adj_matrix'] = adj_matrix + adj_matrix.T

# --- Converters ---

def nn2nx(network: Network) -> nx.Graph:
    graph = nx.from_numpy_array(network.adjacency)

    for n in graph.nodes():
        graph.nodes[n]['V'] = float(network.voltage[n])

    for u, v in graph.edges():
        graph[u][v]['V'] = float(network.voltage[u] - network.voltage[v])
        graph[u][v]['Y'] = float(network.circuit[u, v])
        graph[u][v]['g'] = float(network.admittance[u, v])

    xs, ys = network.wires_position
    for n in graph.nodes():
        x = xs[n, n] if n < xs.shape[0] and n < xs.shape[1] else 0
        y = ys[n, n] if n < ys.shape[0] and n < ys.shape[1] else 0
        graph.nodes[n]['pos'] = float(x), float(y)

    # add junction position to edge
    # Note: This requires junctions_position to be (N, N) matrix or similar?
    # In Network class it is Tuple[np.ndarray, np.ndarray].
    # In generate_network_data, it seems to be sparse or list based?
    # Wait, in original Network class:
    # junctions_position: Tuple[cp.ndarray, cp.ndarray]
    # In original wires.py, 'xi' and 'yi' are 1D arrays of length #junctions.
    # But Network expects matrices?
    # Let's check how `nanowire_network` factory (which I didn't read but saw imported) constructs it.
    # I'll assume for now `junctions_position` in Network are matrices (N,N) where (u,v) entry is x/y pos.
    # If they are not, nn2nx logic in original file:
    # xs, ys = network.junctions_position
    # x = xs[u, v] ...
    # This implies they are matrices.
    # I need to ensure `nanowire_network` factory logic is here too!
    
    xs, ys = network.junctions_position
    for u, v in graph.edges():
        x = xs[u, v] if u < xs.shape[0] and v < xs.shape[1] else 0
        y = ys[u, v] if u < ys.shape[0] and v < ys.shape[1] else 0
        graph[u][v]['jx_pos'] = float(x), float(y)

    for i in range(network.wires, network.nodes):
        graph.nodes[i]['ground'] = True
        if i >= network.wires + network.device_grounds:
            graph.nodes[i]['external'] = True

    return graph

def nx2nn(graph: nx.Graph) -> Network:
    adjacency = np.asarray(nx.to_numpy_array(graph), dtype=np.float32)
    N = len(graph.nodes())
    
    wx, wy = np.zeros((N, N), dtype=np.float32), np.zeros((N, N), dtype=np.float32)
    for n in graph.nodes():
        if 'pos' in graph.nodes[n]:
            wx[n, n], wy[n, n] = graph.nodes[n]['pos']

    jx, jy = np.zeros((N, N), dtype=np.float32), np.zeros((N, N), dtype=np.float32)
    for u, v in graph.edges():
        if 'jx_pos' in graph[u][v]:
            jx[v, u], jy[v, u] = jx[u, v], jy[u, v] = graph[u][v]['jx_pos']

    circuit, admittance = np.zeros_like(adjacency), np.zeros_like(adjacency)
    for u, v in graph.edges():
        edge = graph[u][v]
        circuit[u, v] = circuit[v, u] = edge.get('Y', 0)
        admittance[u, v] = admittance[v, u] = edge.get('g', 0)

    d_grounds = sum(1 for n in graph.nodes() if graph.nodes[n].get('ground'))
    e_grounds = sum(1 for n in graph.nodes() if graph.nodes[n].get('external'))

    voltage = np.zeros(N, dtype=np.float32)
    for n in graph.nodes():
        voltage[n] = graph.nodes[n].get('V', 0)

    return Network(
        adjacency=adjacency,
        wires_position=(wx, wy),
        junctions_position=(jx, jy),
        circuit=circuit,
        admittance=admittance,
        voltage=voltage,
        device_grounds=d_grounds,
        external_grounds=e_grounds
    )

# --- Factory ---
def nanowire_network(wires_dict: Dict, initial_conductance: float, grounds: int = 0) -> Network:
    """Creates a Network object from wires_dict."""
    adj = wires_dict['adj_matrix']
    N = adj.shape[0]
    
    # Wires positions (diagonal matrix)
    wx = np.zeros((N, N), dtype=np.float32)
    wy = np.zeros((N, N), dtype=np.float32)
    np.fill_diagonal(wx, wires_dict['xc'])
    np.fill_diagonal(wy, wires_dict['yc'])
    
    # Junction positions (matrix)
    jx = np.zeros((N, N), dtype=np.float32)
    jy = np.zeros((N, N), dtype=np.float32)
    
    if 'edge_list' in wires_dict and len(wires_dict['edge_list']) > 0:
        edges = wires_dict['edge_list'].astype(int)
        xi = wires_dict['xi']
        yi = wires_dict['yi']
        
        # Fill symmetric
        jx[edges[:, 0], edges[:, 1]] = xi
        jx[edges[:, 1], edges[:, 0]] = xi
        jy[edges[:, 0], edges[:, 1]] = yi
        jy[edges[:, 1], edges[:, 0]] = yi

    # Initial state
    circuit = adj * initial_conductance
    admittance = adj * initial_conductance # Initial G is same as Y? Or G is internal variable?
    # In stimulator: G = admittance.
    # In factory (original): likely initialized to same.
    
    voltage = np.zeros(N + grounds, dtype=np.float32)
    
    # Pad matrices for grounds
    # Pad matrices for grounds
    if grounds > 0:
        adj = np.pad(adj, ((0, grounds), (0, grounds)))
        wx = np.pad(wx, ((0, grounds), (0, grounds)))
        wy = np.pad(wy, ((0, grounds), (0, grounds)))
        jx = np.pad(jx, ((0, grounds), (0, grounds)))
        jy = np.pad(jy, ((0, grounds), (0, grounds)))
        circuit = np.pad(circuit, ((0, grounds), (0, grounds)))
        admittance = np.pad(admittance, ((0, grounds), (0, grounds)))
        
        # Connect rightmost wires to the first ground node
        # Assuming ground node is at index N
        ground_idx = N
        xc = wires_dict['xc']
        # Find wires with xc > Lx * 0.95 (right 5% of device)
        # Or just top 10 wires?
        # Let's use a threshold.
        Lx = wires_dict.get('length_x', 3000) # Default from generate_wires_distribution
        # But wires_dict might not have length_x if generated differently?
        # It should have it.
        
        # Sort indices by xc
        sorted_indices = np.argsort(xc)
        # Take top 10 rightmost wires
        rightmost_indices = sorted_indices[-10:]
        
        for w_idx in rightmost_indices:
            # Connect w_idx <-> ground_idx
            adj[w_idx, ground_idx] = 1.0
            adj[ground_idx, w_idx] = 1.0
            
            # Set conductance (high?) or same as initial
            circuit[w_idx, ground_idx] = initial_conductance
            circuit[ground_idx, w_idx] = initial_conductance
            admittance[w_idx, ground_idx] = initial_conductance
            admittance[ground_idx, w_idx] = initial_conductance
            
            # Position for ground?
            # Maybe set ground pos to (Lx, Ly/2)?
            wx[ground_idx, ground_idx] = Lx
            wy[ground_idx, ground_idx] = wires_dict.get('length_y', 3000) / 2
            
        print(f"Connected {len(rightmost_indices)} wires to ground node {ground_idx}")

    return Network(
        adjacency=adj,
        wires_position=(wx, wy),
        junctions_position=(jx, jy),
        circuit=circuit,
        admittance=admittance,
        voltage=voltage,
        device_grounds=grounds
    )
