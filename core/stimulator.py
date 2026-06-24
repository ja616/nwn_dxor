import numpy as np
from typing import Dict
from .datasheet import Datasheet
from .network import Network

# Use numpy as cp
cp = np

def stimulate(
        graph: Network,
        datasheet: Datasheet,
        delta_time: float,
        inputs: Dict[int, float]
):
    """
    Stimulate the network through voltage-inputs on given pins.
    The function directly modify the passed graph.
    """
    # update weights of the edges
    update_conductance(graph, datasheet, delta_time)

    # update voltage values of the nodes
    modified_voltage_node_analysis(graph, inputs)


def update_conductance(net: Network, datasheet: Datasheet, delta_time: float):
    """
    Update weights of the nanowires junctions.
    """
    # Slicing to exclude external grounds if any
    limit = -net.external_grounds if net.external_grounds > 0 else None
    
    A = net.adjacency[:limit, :limit] if limit else net.adjacency
    G = net.admittance[:limit, :limit] if limit else net.admittance
    V = net.voltage[:limit] if limit else net.voltage

    # calculate delta voltage on a junction
    # V.reshape(-1, 1) is column vector, A*V broadcasts?
    # A is adjacency (0/1).
    # We want V_i - V_j for connected nodes.
    # V.reshape(-1, 1) - V is matrix where M_ij = V_i - V_j.
    # We only care where A_ij = 1.
    delta_v = cp.absolute(V.reshape(-1, 1) - V) * A 

    # excitation and depression rate coefficients
    kp = datasheet.kp0 * cp.exp(datasheet.eta_p * delta_v)
    kd = datasheet.kd0 * cp.exp(-datasheet.eta_d * delta_v)
    kpd = kp + kd

    # calculate and set admittance [0-1]
    # partial = kd / kp * G * cp.exp(-delta_time * kpd) # This looks like the formula
    # Avoid division by zero if kp is 0? kp0 > 0 so kp > 0.
    partial = (kd / kp) * G * cp.exp(-delta_time * kpd)
    
    # Update G
    # G_new = A * (kp / kpd) * (1 + partial) ? 
    # Original code: G = A * kp / kpd * (1 + partial)
    G_new = A * (kp / kpd) * (1 + partial)
    
    if limit:
        net.admittance[:limit, :limit] = G_new
    else:
        net.admittance = G_new

    # calculate and set circuit conductance
    # Y = G * (Y_max - Y_min) + Y_min ?
    # Original: partial = G * (datasheet.Y_max - datasheet.Y_min)
    # Y = A * (datasheet.Y_min + partial)
    partial_Y = G_new * (datasheet.Y_max - datasheet.Y_min)
    Y = A * (datasheet.Y_min + partial_Y)
    
    if limit:
        net.circuit[:limit, :limit] = Y
    else:
        net.circuit = Y


def modified_voltage_node_analysis(network: Network, inputs: Dict[int, float]):
    """
    Execute the Modified Nodal Analysis for voltages calculation.
    """
    voltages = [v for _, v in sorted(inputs.items())]
    voltages = cp.asarray(voltages, dtype=cp.float32)
    
    # Z vector: [0...0, V_sources]
    Z = cp.append(cp.zeros(network.wires), voltages)

    # B matrix: Incidence of sources
    B = cp.zeros((network.wires, len(inputs)))
    for idx, (source_node, _) in enumerate(sorted(inputs.items())):
        # source_node is index in network.
        # But network.wires is count of wires.
        # If source_node < network.wires, it works.
        B[source_node][idx] = 1

    # G matrix: Conductance matrix (Laplacian-like)
    # G_ij = -Y_ij for i != j
    # G_ii = sum(Y_ik)
    Y_mat = network.circuit
    G = cp.negative(Y_mat)
    summa = cp.negative(cp.sum(G, axis=1))
    # Add small leakage to prevent singularity from isolated nodes
    summa += 1e-6
    np.fill_diagonal(G, summa)

    # Construct MNA matrix Y_mna
    # [ G   B ]
    # [ B.T D ]
    # where D is zeros for independent voltage sources
    
    # Top part: [G_wires, B]
    # We only take the top-left part of G corresponding to wires?
    # Original code: Y = cp.hstack((G[:-network.grounds, :-network.grounds], B))
    # This implies we solve for wires only, and grounds are handled differently?
    # Or grounds are excluded from the system of equations?
    # If grounds are fixed to 0V, they are boundary conditions.
    # If we exclude them from variables, we need to account for current flowing to them.
    # The original code excludes grounds from the matrix size.
    
    limit = -network.grounds if network.grounds > 0 else None
    G_reduced = G[:limit, :limit] if limit else G
    
    Y_top = cp.hstack((G_reduced, B))

    # Bottom part: [B.T, 0]
    B_T = cp.transpose(B)
    D = cp.zeros((len(inputs), len(inputs)))
    Y_bottom = cp.hstack((B_T, D))

    Y_mna = cp.vstack((Y_top, Y_bottom))

    # Solve Y_mna * X = Z
    # X = [V_wires, I_sources]
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.linalg import spsolve
        Y_mna_sparse = csr_matrix(Y_mna)
        X = spsolve(Y_mna_sparse, Z)
        
        # Extract voltages
        v_wires = X[:-len(inputs)]
        
        # Pad with 0 for grounds
        if network.grounds > 0:
            network.voltage = cp.pad(v_wires, (0, network.grounds))
        else:
            network.voltage = v_wires
            
    except np.linalg.LinAlgError:
        print("Singular matrix in MNA")
        pass
