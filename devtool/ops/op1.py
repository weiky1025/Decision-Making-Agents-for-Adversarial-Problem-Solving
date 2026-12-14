import math

def apply(P, V, assigned) -> list[int]:
    n = len(assigned)
    if n == 0:
        return []
    m = len(V)
    
    # Initialize prod[j] = product of (1 - P[i][j]) for all i assigned to j
    # Also track count per target to help with initialization efficiency if needed, 
    # but direct calculation is O(n*m) which is fine for init.
    prod = [1.0] * m
    
    # Calculate initial prod array
    for i in range(n):
        j = assigned[i]
        p_ij = P[i][j]
        prod[j] *= (1.0 - p_ij)
        
    # Current objective value components are implicit in prod.
    # We want to maximize sum_j V[j] * (1 - prod[j]).
    # Moving weapon k from target a to target b changes the objective.
    # Let delta_obj be the change in total expected damage.
    # Old contribution of a: V[a] * (1 - prod_old[a])
    # New contribution of a: V[a] * (1 - prod_new[a]) where prod_new[a] = prod_old[a] / (1-P[k][a])
    # Old contribution of b: V[b] * (1 - prod_old[b])
    # New contribution of b: V[b] * (1 - prod_new[b]) where prod_new[b] = prod_old[b] * (1-P[k][b])
    # Delta = (New_a + New_b) - (Old_a + Old_b)
    #       = V[a]*(prod_old[a] - prod_new[a]) + V[b]*(prod_old[b] - prod_new[b]) -- wait, sign check
    # Obj = Sum V[j](1-prod[j]).
    # Change at a: V[a](1 - prod_new[a]) - V[a](1 - prod_old[a]) = V[a](prod_old[a] - prod_new[a])
    # Change at b: V[b](1 - prod_new[b]) - V[b](1 - prod_old[b]) = V[b](prod_old[b] - prod_new[b])
    # Total Delta = V[a](prod_old[a] - prod_old[a]/(1-P[k][a])) + V[b](prod_old[b] - prod_old[b]*(1-P[k][b]))
    #             = V[a]*prod_old[a]*(1 - 1/(1-P[k][a])) + V[b]*prod_old[b]*(1 - (1-P[k][b]))
    #             = V[a]*prod_old[a]*( (1-P[k][a]-1)/(1-P[k][a]) ) + V[b]*prod_old[b]*(P[k][b])
    #             = V[a]*prod_old[a]*( -P[k][a]/(1-P[k][a]) ) + V[b]*prod_old[b]*P[k][b]
    # Note: If 1-P[k][a] is very small, this term is large negative.
    
    improved = True
    while improved:
        improved = False
        # Iterate through weapons. Deterministic order.
        for k in range(n):
            old_target = assigned[k]
            best_gain = 1e-9 # Threshold for improvement
            best_new_target = old_target
            
            p_k_old = P[k][old_target]
            denom_old = 1.0 - p_k_old
            
            # Pre-calculate terms for removing k from old_target
            # Gain_remove = V[old_target] * prod[old_target] * (-p_k_old / denom_old)
            # This is the change in obj when we remove k from old_target.
            # Actually, let's just evaluate potential moves to each target j.
            
            # Cost of removing from old_target:
            # prod[old_target] decreases? No, prod is product of (1-p). Removing one factor increases prod towards 1.
            # Wait. prod[j] = Prod_{i in S_j} (1-P[i][j]).
            # If we remove k from old_target, new_prod_old = prod[old_target] / (1-P[k][old_target]).
            # Since 1-P < 1, dividing by it makes prod larger (closer to 1).
            # Larger prod means less damage (1-prod is smaller). So removing hurts.
            # Gain_from_removal = V[old_target] * ( (1 - prod_new_old) - (1 - prod_old_old) )
            #                   = V[old_target] * ( prod_old_old - prod_new_old )
            #                   = V[old_target] * ( prod[old_target] - prod[old_target]/denom_old )
            #                   = V[old_target] * prod[old_target] * (1 - 1/denom_old)
            #                   = V[old_target] * prod[old_target] * ( (denom_old - 1)/denom_old )
            #                   = V[old_target] * prod[old_target] * ( -p_k_old / denom_old )
            
            base_gain_remove = V[old_target] * prod[old_target] * (-p_k_old / denom_old) if denom_old > 1e-12 else 0.0
            
            # Now try adding to each target j
            for j in range(m):
                if j == old_target:
                    continue
                
                p_k_j = P[k][j]
                
                # Gain from adding to j:
                # prod_new_j = prod[j] * (1 - p_k_j)
                # Gain_add_j = V[j] * ( (1 - prod_new_j) - (1 - prod[j]) )
                #            = V[j] * ( prod[j] - prod_new_j )
                #            = V[j] * prod[j] * (1 - (1 - p_k_j))
                #            = V[j] * prod[j] * p_k_j
                
                gain_add_j = V[j] * prod[j] * p_k_j
                
                total_gain = base_gain_remove + gain_add_j
                
                if total_gain > best_gain:
                    best_gain = total_gain
                    best_new_target = j
            
            if best_new_target != old_target:
                # Apply move
                # Update prod for old_target
                prod[old_target] /= denom_old
                # Update prod for new_target
                prod[best_new_target] *= (1.0 - P[k][best_new_target])
                # Update assignment
                assigned[k] = best_new_target
                improved = True
                
    return assigned
