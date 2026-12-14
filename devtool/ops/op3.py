import math

def apply(P, V, assigned):
    n = len(assigned)
    m = len(V) if V else 0
    if n == 0 or m == 0:
        return assigned
    
    # Initialize prod[j] = product of (1 - P[i][j]) for all i assigned to j
    # And track current objective value
    prod = [1.0] * m
    for i in range(n):
        j = assigned[i]
        p_ij = P[i][j]
        prod[j] *= (1.0 - p_ij)
    
    def calc_obj():
        obj = 0.0
        for j in range(m):
            obj += V[j] * (1.0 - prod[j])
        return obj
    
    current_obj = calc_obj()
    
    # For each weapon, try moving it to other targets and see if it improves the objective
    # To do this efficiently, we need to compute the delta when moving weapon i from src to dst.
    # 
    # Let src = assigned[i], dst = k
    # When removing i from src:
    #   old_prod_src = prod[src]
    #   new_prod_src = old_prod_src / (1 - P[i][src])  -- careful with division by zero or near-zero
    #   Delta_obj_src = V[src] * (new_prod_src - old_prod_src)  [since obj term is V*(1-prod), change is V*(-delta_prod)]
    #   Actually: contribution change at src = V[src] * ( (1 - new_prod_src) - (1 - old_prod_src) ) = V[src] * (old_prod_src - new_prod_src)
    #   
    # When adding i to dst:
    #   old_prod_dst = prod[dst]
    #   new_prod_dst = old_prod_dst * (1 - P[i][dst])
    #   Contribution change at dst = V[dst] * ( (1 - new_prod_dst) - (1 - old_prod_dst) ) = V[dst] * (old_prod_dst - new_prod_dst)
    #
    # Total delta = V[src]*(prod[src] - prod[src]/(1-P[i][src])) + V[dst]*(prod[dst] - prod[dst]*(1-P[i][dst]))
    #             = V[src]*prod[src]*(1 - 1/(1-P[i][src])) + V[dst]*prod[dst]*(1 - (1-P[i][dst]))
    #             = V[src]*prod[src]*(-P[i][src]/(1-P[i][src])) + V[dst]*prod[dst]*P[i][dst]
    #             = -V[src]*prod[src]*P[i][src]/(1-P[i][src]) + V[dst]*prod[dst]*P[i][dst]
    #
    # Note: If 1-P[i][src] is very small, we need to handle carefully. But since P is probability 0-1, let's assume it's not exactly 1.
    
    improved = True
    while improved:
        improved = False
        for i in range(n):
            src = assigned[i]
            p_i_src = P[i][src]
            one_minus_p_i_src = 1.0 - p_i_src
            
            # Avoid division by zero/near-zero issues
            if one_minus_p_i_src < 1e-15:
                continue
                
            # Compute the "cost" of keeping i at src vs potential gains elsewhere
            # Removal gain/loss component (negative because we lose coverage at src):
            rem_term = -V[src] * prod[src] * p_i_src / one_minus_p_i_src
            
            best_delta = 0.0
            best_dst = src
            
            for dst in range(m):
                if dst == src:
                    continue
                p_i_dst = P[i][dst]
                add_term = V[dst] * prod[dst] * p_i_dst
                delta = rem_term + add_term
                
                if delta > best_delta + 1e-12:
                    best_delta = delta
                    best_dst = dst
            
            if best_delta > 1e-12:
                # Apply move: update prod values
                # Remove i from src
                prod[src] /= one_minus_p_i_src
                # Add i to best_dst
                p_i_best = P[i][best_dst]
                prod[best_dst] *= (1.0 - p_i_best)
                
                assigned[i] = best_dst
                current_obj += best_delta
                improved = True
    
    return assigned
