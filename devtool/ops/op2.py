import math

def apply(P, V, assigned) -> list[int]:
    n = len(assigned)
    if n == 0:
        return []
    m = len(V)
    
    # Initialize prod[j] = product of (1 - P[i][j]) for all i assigned to j
    prod = [1.0] * m
    counts = [0] * m
    
    for i in range(n):
        j = assigned[i]
        p_val = 1.0 - P[i][j]
        prod[j] *= p_val
        counts[j] += 1
        
    def calc_gain(i, old_j, new_j):
        """Calculate change in objective if weapon i moves from old_j to new_j."""
        if old_j == new_j:
            return 0.0
            
        p_old = 1.0 - P[i][old_j]
        p_new = 1.0 - P[i][new_j]
        
        # Effect on old target j=old_j
        # Current contribution: V[old_j] * (1 - prod[old_j])
        # New prod: prod[old_j] / p_old
        # Gain_old = V[old_j] * ( (1 - prod[old_j]/p_old) - (1 - prod[old_j]) )
        #          = V[old_j] * ( prod[old_j] - prod[old_j]/p_old )
        #          = V[old_j] * prod[old_j] * (1 - 1/p_old)
        
        if p_old <= 1e-9:
             # Avoid division by zero, though P is prob so p_old < 1 usually. 
             # If P[i][old_j] == 1, removing it might drastically reduce coverage?
             # Actually if p_old is 0 (P=1), prod becomes 0. Moving away makes prod non-zero?
             # Let's stick to standard formula but guard against div by zero.
             gain_old = -V[old_j] # Worst case approximation or handle specifically
        else:
            gain_old = V[old_j] * prod[old_j] * (1.0 - 1.0 / p_old)
            
        # Effect on new target j=new_j
        # Current contribution: V[new_j] * (1 - prod[new_j])
        # New prod: prod[new_j] * p_new
        # Gain_new = V[new_j] * ( (1 - prod[new_j]*p_new) - (1 - prod[new_j]) )
        #          = V[new_j] * ( prod[new_j] - prod[new_j]*p_new )
        #          = V[new_j] * prod[new_j] * (1 - p_new)
        
        gain_new = V[new_j] * prod[new_j] * (1.0 - p_new)
        
        return gain_old + gain_new

    # Strategy: Greedy improvement with limited passes to ensure speed on large instances
    # We sort weapons by potential impact or just iterate. 
    # To be efficient for 500x200, we avoid O(N*M) per step if possible, 
    # but here N*M is 100k, which is fine for a few passes.
    
    improved = True
    pass_count = 0
    max_passes = 3 # Limit passes for determinism and speed
    
    while improved and pass_count < max_passes:
        improved = False
        pass_count += 1
        
        # Iterate through all weapons
        for i in range(n):
            current_j = assigned[i]
            best_gain = 1e-6 # Threshold for accepting improvement
            best_new_j = current_j
            
            # Evaluate moving weapon i to any other target
            # Optimization: Only consider targets where this weapon has significant probability
            # Or simply scan all m. m=200 is small.
            
            for k in range(m):
                if k == current_j:
                    continue
                
                # Quick check: if P[i][k] is very low, likely no gain unless target is empty/low cov
                # But let's calculate exact gain using incremental logic
                
                gain = calc_gain(i, current_j, k)
                
                if gain > best_gain:
                    best_gain = gain
                    best_new_j = k
            
            if best_new_j != current_j:
                # Apply move
                old_j = current_j
                new_j = best_new_j
                
                p_old = 1.0 - P[i][old_j]
                p_new = 1.0 - P[i][new_j]
                
                # Update prod and counts for old target
                # prod[old_j] /= p_old
                if p_old > 1e-9:
                    prod[old_j] /= p_old
                else:
                    # Recalculate if numerical instability risk, but usually rare
                    # For safety in pure python without heavy libs, assume valid probs
                    pass 
                counts[old_j] -= 1
                
                # Update prod and counts for new target
                prod[new_j] *= p_new
                counts[new_j] += 1
                
                assigned[i] = new_j
                improved = True
                
    return assigned
