import numpy as np
from tqdm import tqdm
from typing import List, Dict
from .network import Network
from .datasheet import Datasheet
from .stimulator import stimulate

class Evolution:
    """
    Handles the time-evolution of the network.
    """
    def __init__(self, network: Network, datasheet: Datasheet, dt: float = 0.01):
        self.network = network
        self.datasheet = datasheet
        self.dt = dt
        
        # Store initial conductance state for resetting
        if hasattr(self.network, 'G'):
            # Copy specific to CuPy or NumPy
            if hasattr(self.network.G, 'copy'):
               self.G0 = self.network.G.copy()
            else:
               self.G0 = np.array(self.network.G)

    def run(self, 
            input_sequence: np.ndarray, 
            source_node: int, 
            readout_nodes: List[int],
            pbar: bool = True) -> np.ndarray:
        """
        Runs the simulation for the given input sequence.
        
        Args:
            input_sequence: 1D array of voltage values.
            source_node: Index of the source node.
            readout_nodes: List of indices to record.
            
        Returns:
            recorded_voltages: (time, num_readouts) array.
        """
        total_steps = len(input_sequence)
        num_readouts = len(readout_nodes)
        recorded_voltages = np.zeros((total_steps, num_readouts))
        
        # Map node ID to column index
        node_to_idx = {node: i for i, node in enumerate(readout_nodes)}
        
        iterator = tqdm(range(total_steps)) if pbar else range(total_steps)
        
        for t in iterator:
            input_val = input_sequence[t]
            
            # Stimulate
            stimulate(self.network, self.datasheet, self.dt, {source_node: input_val})
            
            # Record
            # network.voltage might be cupy array
            current_voltages = self.network.voltage
            if hasattr(current_voltages, 'get'): # Check if CuPy
                current_voltages = current_voltages.get()
            
            for i, node in enumerate(readout_nodes):
                recorded_voltages[t, i] = current_voltages[node]
                
                
        return recorded_voltages

    def reset_state(self):
        """
        Resets the network state variables (Conductance) to initial values.
        """
        if hasattr(self, 'G0') and hasattr(self.network, 'G'):
            # Restore initial conductance
            if hasattr(self.network.G, 'copy_from'): # CuPy
                 self.network.G.copy_from(self.G0)
            elif hasattr(self.network.G, 'set'): # Some custom objects?
                 pass 
            else: # NumPy or similar
                np.copyto(self.network.G, self.G0)

