import sys, pickle, json
import numpy as np
from pathlib import Path
from itertools import combinations

sys.path.append(str(Path(__file__).resolve().parents[2]))
from core.network import generate_wires_distribution, generate_adj_matrix, nanowire_network
from core.stimulator import stimulate
from core.datasheet import Datasheet
from config import OUTPUT_DIR, SEEDS, NETWORKS, DELAYS, TOTAL_LENGTH, VOLTAGE_MAP

def memory_efficient_detect_junctions(wires_dict):
    xa, ya = wires_dict['xa'], wires_dict['ya']
    xb, yb = wires_dict['xb'], wires_dict['yb']
    delta_x, delta_y = xa - xb, ya - yb
    x_ranges = [(min(_), max(_)) for _ in zip(xa, xb)]
    y_ranges = [(min(_), max(_)) for _ in zip(ya, yb)]
    m = xa * yb - ya * xb

    def junction(first: int, second: int):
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
    junctions = ((_, junction(*_)) for _ in combinations(wires_count, 2))
    junctions = dict(filter(lambda _: _[1], junctions))

    xj = np.array([*map(lambda _: _[0], junctions.values())], dtype=np.float32)
    yj = np.array([*map(lambda _: _[0], junctions.values())], dtype=np.float32)
    edge_list = np.array([*junctions.keys()], dtype=np.float32)

    if not edge_list.size:
        wires_dict['number_of_junctions'] = 0
        wires_dict['xi'], wires_dict['yi'], wires_dict['edge_list'] = np.array([]), np.array([]), np.array([])
        return

    wires_dict['number_of_junctions'] = len(edge_list)
    wires_dict['xi'], wires_dict['yi'], wires_dict['edge_list'] = xj, yj, edge_list

def create_network(seed, wires, lx, ly, disp):
    datasheet = Datasheet(wires_count=wires, Lx=lx, Ly=ly, centroid_dispersion=disp, seed=seed)
    wires_dict = generate_wires_distribution(
        number_of_wires=datasheet.wires_count, wire_av_length=datasheet.mean_length,
        wire_dispersion=datasheet.std_length, centroid_dispersion=datasheet.centroid_dispersion,
        seed=datasheet.seed, Lx=datasheet.Lx, Ly=datasheet.Ly
    )
    memory_efficient_detect_junctions(wires_dict)
    generate_adj_matrix(wires_dict)
    network = nanowire_network(wires_dict, initial_conductance=datasheet.Y_min, grounds=1)
    return network, datasheet

if __name__ == "__main__":
    for seed in SEEDS:
        for net_name, (wires, lx, ly, disp, electrodes) in NETWORKS.items():
            network, datasheet = create_network(seed, wires, lx, ly, disp)
            
            with open(OUTPUT_DIR / f'network_{net_name}_s{seed}.pkl', 'wb') as f:
                pickle.dump(network, f)
                
            xc = network.wires_position[0].diagonal()
            yc = network.wires_position[1].diagonal()
            
            source_A = int(np.argmin(xc)) # Leftmost
            source_B = int(np.argmax(yc)) # Topmost
            drain = int(np.argmax(xc))    # Rightmost
            
            exclude = {source_A, source_B, drain}
            candidates = [i for i in range(network.wires) if i not in exclude]
            
            np.random.seed(seed)
            readouts = np.random.choice(candidates, electrodes - 3, replace=False).tolist()
            record_nodes = [source_A, source_B, drain] + readouts
            
            with open(OUTPUT_DIR / f'mapping_{net_name}_s{seed}.json', 'w') as f:
                json.dump({node: i for i, node in enumerate(record_nodes)}, f)
            
            for delay in DELAYS:
                print(f"Running {net_name} | Seed {seed} | Delay {delay}")
                A = np.load(OUTPUT_DIR / f'input_A_tau{delay}.npy')
                B = np.load(OUTPUT_DIR / f'input_B_tau{delay}.npy')
                
                network.voltage.fill(0)
                network.admittance.fill(datasheet.Y_min)
                
                signals = np.zeros((TOTAL_LENGTH, electrodes))
                for t in range(TOTAL_LENGTH):
                    inputs = {source_A: VOLTAGE_MAP[int(A[t])], source_B: VOLTAGE_MAP[int(B[t])]}
                    stimulate(network, datasheet, delta_time=0.01, inputs=inputs)
                    signals[t, :] = network.voltage[record_nodes]
                    
                np.save(OUTPUT_DIR / f'raw_{net_name}_s{seed}_tau{delay}.npy', signals)
