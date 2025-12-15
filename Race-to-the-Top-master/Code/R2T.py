# -*- coding: utf-8 -*-
import getopt
import math
import sys
import random
import cplex
import numpy as np
import time
import gc
import multiprocessing
from multiprocessing.sharedctypes import Value
from ctypes import c_double
manager = multiprocessing.Manager()
gc.enable()

# ---------- DEBUG SWITCH ----------
DEBUG_PREFILTER = False  # if True, skip prefilter/aggregation (useful to compare old behavior)
# -----------------------------------

class Optimizer(cplex.callbacks.SimplexCallback):
    def __call__(self):
        global primals
        global duals
        global stop_primals
        global stop_duals
        global early_stops
        global global_max
        value = self.get_objective_value()
        # Use lock when updating global_max to avoid races
        if self.LP_type==0:
            primals[self.tau_index] = value
            # Update the threshold for early stop under lock
            with global_max.get_lock():
                if global_max.value <= self.factor + value:
                    global_max.value = self.factor + value
            # If the dual/primal has already stopped or early stop flagged
            if stop_duals[self.tau_index]==1 or abs(duals[self.tau_index]-value)<=self.tau or early_stops[self.tau_index]==1:
                self.abort()
        else:
            duals[self.tau_index] = value
            # Candidate bound check (dual + factor)
            if value + self.factor < global_max.value:
                early_stops[self.tau_index] = 1
                self.abort()
            if stop_primals[self.tau_index]==1 or abs(primals[self.tau_index]-value)<=self.tau:
                self.abort()


def ReadInput():
    global input_file_path
    #Store the ids of entities
    global entities
    #The connections between entities and join results
    global connections
    #The DS
    global downward_sensitivity
    #The aggregation values of join results
    global aggregation_values
    #The real query result
    global real_query_result
    #The dictionary to store the tuples' sensitivities
    entities_sensitivity_dic = {}
    #The dictionary to re-id entities
    id_dic = {}
    #The number of base table tuples
    id_num = 0
    #Collect the DS
    downward_sensitivity = 0
    #The variable is repsented one entity
    entities = []
    connections = []
    aggregation_values = []
    input_file = open(input_file_path,'r')
    for line in input_file.readlines():
        elements = line.split()
        if len(elements) == 0:
            continue
        connection = []
        #The first value is the aggregation value
        aggregation_value = float(elements[0])
        #For each entity contribution to that join result
        for element in elements[1:]:
            element = int(element)
            #Re-order the IDs
            if element in id_dic.keys():
                element = id_dic[element]
            else:
                entities.append(id_num)
                id_dic[element] = id_num
                element = id_num
                id_num+=1
            #Update the entity's sensitivity
            if element in entities_sensitivity_dic.keys():
                entities_sensitivity_dic[element]+=aggregation_value
            else:
                entities_sensitivity_dic[element]=aggregation_value
            #Update the DS
            if downward_sensitivity<=entities_sensitivity_dic[element]:
                downward_sensitivity = entities_sensitivity_dic[element];
            connection.append(element)
        connections.append(connection)
        aggregation_values.append(aggregation_value)
    real_query_result = sum(aggregation_values)


def LapNoise():
    a = random.uniform(0,1)
    b = math.log(1/(1-a))
    c = random.uniform(0,1)
    if c>0.5:
        return b
    else:
        return -b


# ------------------ NEW: Pre-filtering ------------------
def PreFilterJoinVariables(connections_in, aggregation_values_in, threshold=0.0):
    """
    Conservative prefilter:
      - remove variables with aggregation_value == 0
      - remove variables with empty connections
    Returns (connections_filtered, aggregation_values_filtered, orig_to_filtered_map)
    """
    connections_filtered = []
    aggregation_values_filtered = []
    orig_to_filtered_map = {}  # original index -> new index
    for idx, (conn, agg) in enumerate(zip(connections_in, aggregation_values_in)):
        if agg == 0:
            continue
        if conn is None or len(conn) == 0:
            continue
        # Optionally more advanced checks can go here (e.g., ub_i computation)
        new_idx = len(connections_filtered)
        connections_filtered.append(list(conn))
        aggregation_values_filtered.append(float(agg))
        orig_to_filtered_map[idx] = new_idx
    return connections_filtered, aggregation_values_filtered, orig_to_filtered_map


# ------------------ NEW: Aggregate columns by exact pattern ------------------
def AggregateColumnsByPattern(connections_in, aggregation_values_in):
    """
    Group variables by tuple(connections[i]) signature (exact same referencing set).
    Returns:
      - connections_agg: list of unique connection patterns
      - aggregation_values_agg: sum of aggregation_values for that pattern
      - agg_map: dict mapping original_filtered_index -> agg_index
    """
    pattern_to_idx = {}
    connections_agg = []
    aggregation_values_agg = []
    agg_map = {}
    for idx, (conn, agg) in enumerate(zip(connections_in, aggregation_values_in)):
        key = tuple(sorted(conn))  # sort to have canonical signature
        if key in pattern_to_idx:
            pidx = pattern_to_idx[key]
            aggregation_values_agg[pidx] += agg
            agg_map[idx] = pidx
        else:
            pidx = len(connections_agg)
            pattern_to_idx[key] = pidx
            connections_agg.append(list(key))
            aggregation_values_agg.append(float(agg))
            agg_map[idx] = pidx
    return connections_agg, aggregation_values_agg, agg_map


# ------------------ NEW: Fast greedy heuristic for LP ------------------
def FastGreedyLP(tau, connections_local, aggregation_values_local):
    """
    Greedy linear-time heuristic:
      - initialize each entity's remaining capacity = tau
      - sort variables by aggregation_values descending (large contributions first)
      - for each variable, can_assign = min(aggregation_value, min(entity_remaining over its connections))
        if can_assign > 0: assign it, reduce entity_remaining, add to objective
    Returns:
      - primal_value (greedy feasible objective)
      - dual_upper_estimate (simple fast dual upper bound estimate)
    """
    num_entities = 0
    for conn in connections_local:
        for e in conn:
            if e+1 > num_entities:
                num_entities = e+1
    entity_remaining = [tau] * num_entities
    indexed = list(enumerate(aggregation_values_local))
    # sort descending by aggregation value (bigger first)
    indexed.sort(key=lambda x: x[1], reverse=True)
    primal_val = 0.0
    for idx, agg in indexed:
        conn = connections_local[idx]
        if not conn:
            continue
        # find min remaining capacity among entities in conn
        min_rem = min(entity_remaining[e] for e in conn)
        can_assign = min(agg, min_rem)
        if can_assign > 0:
            primal_val += can_assign
            for e in conn:
                entity_remaining[e] -= can_assign
    # A cheap dual upper bound estimate:
    # For each entity, compute sum of agg_values for variables referencing it, then min(tau, that sum)
    # sum those mins -> feasible dual objective upper bound
    sum_per_entity = [0.0] * num_entities
    for agg, conn in zip(aggregation_values_local, connections_local):
        for e in conn:
            sum_per_entity[e] += agg
    dual_estimate = sum(min(tau, s) for s in sum_per_entity)
    return primal_val, dual_estimate


# ------------------ NEW: Weighted round robin assignment ------------------
def WeightedRoundRobinAssign(tau_ids, cost_estimates, processor_num):
    """
    tau_ids: list of tau indices (i)
    cost_estimates: dict i -> cost (e.g., number of variables after prefilter)
    Returns: list of lists: arrangement_of_tau_ids per processor
    """
    # Initialize empty buckets
    buckets = [[] for _ in range(processor_num)]
    bucket_costs = [0.0] * processor_num
    # Sort taus by descending cost
    sorted_taus = sorted(tau_ids, key=lambda x: cost_estimates.get(x, 0), reverse=True)
    for t in sorted_taus:
        # find bucket with smallest total cost
        min_idx = min(range(processor_num), key=lambda k: bucket_costs[k])
        buckets[min_idx].append(t)
        bucket_costs[min_idx] += cost_estimates.get(t, 0)
    return buckets


def RunAlgorithm():
    global global_sensitivity
    global connections
    global downward_sensitivity
    global epsilon
    global beta
    global real_query_result
    global approximate_factor
    #Used to store the primals and duals of LPs
    global primals
    global duals
    #Used for the optimizations
    #Stop the LP if its dual/primal stops
    global stop_primals
    global stop_duals
    #Used for the earily stop
    global early_stops
    global global_max
    #Also global mapping results from prefilter/aggregate
    global orig_to_filtered_map
    global agg_map_global
    #Base of Log function
    base = 5.5
    #The number of all tau's
    max_i = int(math.log(global_sensitivity,base))
    if max_i<=1:
        max_i+=1
    #Used to store the results
    #The Q(I,tau)
    Q_tau = {}
    #The Q(I,tau)-factor+Noise
    tilde_Q_tau = {}
    #The Q(I,tau)+Noise
    hat_Q_tau = {}
    #Initialize the variables for optimizations
    primals = manager.dict()
    duals = manager.dict()
    stop_primals = manager.dict()
    stop_duals = manager.dict()
    early_stops = manager.dict()
    global_max = Value(c_double, -global_sensitivity/epsilon,lock=True)

    # ---------- Pre-filter and aggregation ----------
    if DEBUG_PREFILTER:
        # keep original
        filtered_connections = connections
        filtered_aggregation_values = aggregation_values
        orig_to_filtered_map = {i:i for i in range(len(connections))}
        agg_map_global = {i:i for i in range(len(connections))}
    else:
        # conservative prefilter
        filtered_connections, filtered_aggregation_values, orig_to_filtered_map = PreFilterJoinVariables(connections, aggregation_values)
        # aggregate by exact column pattern
        filtered_connections, filtered_aggregation_values, agg_map = AggregateColumnsByPattern(filtered_connections, filtered_aggregation_values)
        # Build agg_map_global: map original index -> aggregated index
        agg_map_global = {}
        for orig_idx, filt_idx in orig_to_filtered_map.items():
            agg_map_global[orig_idx] = agg_map[filt_idx]
    # expose to globals for LPSolver to use
    connections = filtered_connections
    aggregation_values_local = filtered_aggregation_values

    # Estimate per-tau cost (we use number of variables after filtering as cost proxy)
    estimated_cost_per_tau = {}
    #The number of all tau's
    tau_list = []
    for ii in range(max_i):
        i = max_i-ii
        tau_list.append(i)
        estimated_cost_per_tau[i] = max(1, len(connections))  # proxy: variables count (could be refined)

    # Assign the tau's using weighted round robin
    arrangement_of_tau_ids = WeightedRoundRobinAssign(tau_list, estimated_cost_per_tau, processor_num)

    #Initialize Q arrays and noise/incumbents
    for i in tau_list:
        tau = math.pow(base,i)
        Q_tau[i] = 0
        hat_Q_tau[i] = LapNoise()*tau/epsilon*max_i*(approximate_factor+1)
        tilde_Q_tau[i] = hat_Q_tau[i]-tau/epsilon*max_i*math.log(max_i/beta)*(approximate_factor+1)
        primals[i] = 0
        duals[i] = 10*real_query_result
        stop_duals[i] = 0
        stop_primals[i] = 0
        early_stops[i] = 0

    #Create the processors (each process gets list of tau indices)
    threads = []
    for p in range(processor_num):
        threads.append(multiprocessing.Process(target=ThresholdRunAlgorithm, args=(base, downward_sensitivity, arrangement_of_tau_ids[p], 1, tilde_Q_tau)))
        threads[p].start()
    for p in range(processor_num):
        threads[p].join()

    #Obtain the tau with maximum tilde_Q_tau
    max_ind = 1
    max_val = -1e300
    for i in tau_list:
        tau = math.pow(base,i)
        if tau>=downward_sensitivity:
            Q_tau[i] = real_query_result
        else:
            if stop_duals[i]==1:
                Q_tau[i] = duals[i]
            else:
                Q_tau[i] = primals[i]
        hat_Q_tau[i] += Q_tau[i]
        tilde_Q_tau[i] += Q_tau[i]
        #If the LP is early stopped do not count it
        if early_stops[i]==1:
            continue
        if tilde_Q_tau[i]>max_val:
            max_val = tilde_Q_tau[i]
            max_ind = i
    final_res = tilde_Q_tau[max_ind]
    return final_res


def ThresholdRunAlgorithm(base, downward_sensitivity, assigned_of_tau_ids, LP_type, tilde_Q_tau):
    # For each assigned tau index, run greedy warm-start and then solver if needed
    global connections
    global aggregation_values
    for i in assigned_of_tau_ids:
        tau = math.pow(base,i)
        if tau < downward_sensitivity:
            # Run greedy heuristic first to obtain quick incumbent / dual estimate
            primal_g, dual_est = FastGreedyLP(tau, connections, aggregation_values)
            # Update shared dicts under manager
            primals[i] = max(primals.get(i,0), primal_g)
            duals[i] = min(duals.get(i, 10*real_query_result), dual_est)
            # update global_max if necessary
            try:
                with global_max.get_lock():
                    if global_max.value < tilde_Q_tau[i] + primals[i]:
                        global_max.value = tilde_Q_tau[i] + primals[i]
            except Exception:
                pass
            # If greedy already proves early-stop (dual_est + factor < global_max) then skip exact solve
            if dual_est + tilde_Q_tau[i] < global_max.value:
                early_stops[i] = 1
                continue
            # Otherwise call the LP solver for that tau
            LPSolver(tau, LP_type, i, tilde_Q_tau[i])


def LPSolver(tau, LP_type, tau_index, factor):
    global entities
    global connections
    global approximate_factor
    global stop_primals
    global stop_duals
    global global_max
    global aggregation_values
    global primals
    global duals
    num_constraints = len(entities)
    num_variables = len(connections)
    if num_variables == 0:
        # Nothing to solve
        primals[tau_index] = 0
        duals[tau_index] = 0
        stop_primals[tau_index] = 1
        stop_duals[tau_index] = 1
        return
    # Set the obj
    cpx = cplex.Cplex()
    cpx.objective.set_sense(cpx.objective.sense.maximize)
    #Set variables: objective coefficients 1 for all variables
    obj = [1.0] * num_variables
    ub = [0.0] * num_variables
    for i in range(num_variables):
        ub[i] = aggregation_values[i]
    cpx.variables.add(obj=obj, ub=ub)
    #Set the right hand side and the sign
    rhs = [tau] * num_constraints
    senses = "L" * num_constraints
    cpx.linear_constraints.add(rhs=rhs, senses=senses)
    #Set the coefficients
    rows = []
    cols = []
    vals = []
    for i in range(num_variables):
        for j in connections[i]:
            rows.append(j)
            cols.append(i)
            vals.append(1.0)
    cpx.linear_constraints.set_coefficients(zip(rows, cols, vals))
    # Silence CPLEX output
    cpx.set_log_stream(None)
    cpx.set_error_stream(None)
    cpx.set_warning_stream(None)
    cpx.set_results_stream(None)
    #Set the optimizer (preserve your choices)
    if LP_type == 0:
        cpx.parameters.lpmethod.set(1)
    else:
        cpx.parameters.lpmethod.set(2)
    # register callback
    optimizer = cpx.register_callback(Optimizer)
    optimizer.threshold = tau * approximate_factor
    optimizer.tau = tau
    optimizer.LP_type = LP_type
    optimizer.tau_index = tau_index
    optimizer.factor = factor
    # Attempt to solve: if greedy already gave optimal-feasible equal to a trivial upper bound we could skip,
    # but that check is done earlier. Here invoke solve and let callback handle early stops.
    try:
        cpx.solve()
    except Exception as e:
        # On solver failure, keep greedy incumbents if any
        print("CPLEX solve error for tau_index", tau_index, ":", e)
        return
    #If get a feasible optimal solution, update the information
    status = cpx.solution.get_status()
    if LP_type == 0 and status == cpx.solution.status.optimal:
        primals[tau_index] = cpx.solution.get_objective_value()
        with global_max.get_lock():
            if global_max.value <= factor + primals[tau_index]:
                global_max.value = factor + primals[tau_index]
        stop_primals[tau_index] = 1
    elif LP_type == 1 and status == cpx.solution.status.optimal:
        duals[tau_index] = cpx.solution.get_objective_value()
        with global_max.get_lock():
            if global_max.value <= factor + duals[tau_index]:
                global_max.value = factor + duals[tau_index]
        stop_duals[tau_index] = 1


def main(argv):
    #The input file including the relationships between aggregations and base tuples
    global input_file_path
    input_file_path = ""
    #Privacy budget
    global epsilon
    epsilon = 0.1
    #Error probablity: with probablity at least 1-beta, the error can be bounded
    global beta
    beta = 0.1
    #The global sensitivity
    global global_sensitivity
    global_sensitivity = 1000000
    #The number of processor
    global processor_num
    processor_num = 10
    #The approximate factor
    global approximate_factor
    approximate_factor = 0
    #The real query result
    global real_query_result
    try:
        opts, args = getopt.getopt(argv,"h:I:e:b:G:p:",["Input=","epsilon=","beta=","GlobalSensitivity=","ProcessorNum="])
    except getopt.GetoptError:
        print("R2T.py -I <input file> -e <epsilon(default 0.1)> -b <beta(default 0.1)> -G <global sensitivity(default 1000,000)> -p <processor number(default 10)>")
        sys.exit(2)
    for opt, arg in opts:
        if opt == '-h':
            print("R2T.py -I <input file> -e <epsilon(default 0.1)> -b <beta(default 0.1)> -G <global sensitivity(default 1000,000)> -p <processor number(default 10)>")
            sys.exit()
        elif opt in ("-I", "--Input"):
            input_file_path = str(arg)
        elif opt in ("-e","--epsilon"):
            epsilon = float(arg)
        elif opt in ("-b","--beta"):
            beta = float(arg)
        elif opt in ("-G","--GlobalSensitivity"):
            global_sensitivity = float(arg)
        elif opt in ("-p","--ProcessorNum"):
            processor_num = int(arg)
    #Two processors for one task: primal and dual
    processor_num = int(processor_num)
    if processor_num <1:
        processor_num = 1
    start = time.time()
    ReadInput()
    res = RunAlgorithm()
    end= time.time()
    print("Query Result")
    print(real_query_result)
    print("Noised Result")
    print(res)
    print("Time")
    print(end-start)


if __name__ == "__main__":
    main(sys.argv[1:])
