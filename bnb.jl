using JuMP, HiGHS

# Press
s_p = 15
c_p = 8000
P_p = 100

# Lathe
s_l = 30
c_l = 4000
P_l = 150

# Constants
max_cost = 40000
max_space = 200

function display_node_type(sense)
    println("\n\n\n $sense node \n")
end

function create_base_model()
    m = Model(HiGHS.Optimizer)

    @variable(m, n_p >= 0)
    @variable(m, n_l >= 0)

    @constraint(m, con_cost, c_p * n_p + c_l * n_l <= max_cost)
    @constraint(m, con_space, s_p * n_p + s_l * n_l <= max_space)

    @objective(m, Max, P_p * n_p + P_l * n_l)

    return m
end

function make_attributes_available(model)
    n_p = variable_by_name(model, "n_p")
    n_l = variable_by_name(model, "n_l")
    con_cost = constraint_by_name(model, "con_cost")
    con_space = constraint_by_name(model, "con_space")

    return n_p, n_l, con_cost, con_space
end

function get_variable_values(model)
    vals_dict = Dict()
    for variable in all_variables(model)
        vals_dict[variable] = value(variable)
    end

    return vals_dict
end

function get_results(model)
    node_data = Dict()
    node_data["params"] = Dict()
    node_data["results"] = Dict()
    node_data["results"]["p*"] = objective_value(model)
    node_data["results"]["x_opt"] = get_variable_values(model)
    node_data["results"]["best_LB"] = get_lower_bound_from_optimum(model)

    return node_data
end

function display_results(model, node_data)
    n_p, n_l, con_cost, con_space = make_attributes_available(model)
    println(string("profit = ", node_data["results"]["p*"]))
    println(string("# of presses = ", node_data["results"]["x_opt"][n_p]))
    println(string("# of lathes = ", node_data["results"]["x_opt"][n_l]))
end

function eval_objective_at_point(model, x1, x2)
    point = Dict(
        variable_by_name(model, "n_p") => x1,
        variable_by_name(model, "n_l") => x2,
    )
    obj_val = value(z -> point[z], objective_function(model))

    return obj_val
end

function get_lower_bound_from_optimum(model)
    n_p, n_l, con_cost, con_space = make_attributes_available(model)
    x_opt = get_variable_values(model)

    n_pLB = floor(x_opt[n_p])
    n_lLB = floor(x_opt[n_l])

    floor_LB = eval_objective_at_point(model, n_pLB, n_lLB)

    return floor_LB
end

function choose_branch_variable(x_opt)
    # Simple heuristic: choose the variable which is furthest from its floor
    #   to branch on
    branch_var = nothing
    remainder = 0

    for (var, val) in x_opt
        if val - floor(val) > remainder
            branch_var = var
            remainder = val - floor(val)
        end
    end

    return branch_var
end

function remove_constraint(model, con_name)
    delete(model, constraint_by_name(model, con_name))
    unregister(model, Symbol(con_name))

    return model
end

function evaluate_leaf_node(m, branch_var, sense, branch_val)
    m = add_constraint(m, branch_var, sense, branch_val, cname="con_leaf")

    optimize!(m)

    if is_solved_and_feasible(m)
        node_data = get_results(m)
        node_data["params"]["sense"] = sense
        node_data["params"]["branch_var"] = branch_var
        node_data["params"]["branch_val"] = branch_val
        display_results(m, node_data)
    else
        println("model is infeasible; node will be pruned")
        node_data = nothing
    end

    m = remove_constraint(m, "con_leaf")

    return node_data
end

function choose_best_node(root_node, candidate_nodes)
    # Determine best upper bound among current candidate nodes
    best_UB = 0

    if isempty(candidate_nodes)
        # If neither LE nor GE qualified as a candidate, return to the root node
        #   and end
        best_node = root_node
    else
        # If at least one of the leaf nodes is a candidate, choose the best new UB
        for (node, data) in candidate_nodes
            if data["results"]["p*"] >= best_UB
                best_UB = data["results"]["p*"]
                best_node = data
            end
        end
    end

    return best_node
end

function add_constraint(m, var, sense, val; cname="")
    if sense == "LE"
        @constraint(m, var <= val, base_name = cname)
    else
        @constraint(m, var >= val, base_name = cname)
    end

    return m
end

function evaluate_LE_and_GE_nodes(m, root_node, branch_var)
    candidate_nodes = Dict()

    # Evaluate p* and x_opt for the LE and GE nodes in succession, discarding
    #   any infeasible nodes
    for sense in ["LE", "GE"]
        display_node_type(sense)
        if sense == "LE"
            val = floor(root_node["results"]["x_opt"][branch_var])
        else
            val = ceil(root_node["results"]["x_opt"][branch_var])
        end

        candidate_nodes[sense] = evaluate_leaf_node(m, branch_var, sense, val)
    end

    candidate_nodes = filter!(p -> !isnothing(p.second), candidate_nodes)

    # Choose best node from among root node and any valid candidates, and
    #   make that the new root node
    root_node = choose_best_node(root_node, candidate_nodes)

    return root_node
end

function check_termination(results)
    stop = false

    if results["best_LB"] == results["p*"]
        stop = true
    end

    return stop
end

function show_final_results(m, results)
    println("\n\n\n Final model \n")
    println(m)
    println(results)
end

function binary_search()
    display_node_type("Root")

    # Create the base model and evaluate the original root node
    m = create_base_model()
    optimize!(m)
    root_node = get_results(m)

    # Iterate over all nodes in the binary tree
    stop = false
    while !stop
        # Choose which variable to branch on
        branch_var = choose_branch_variable(root_node["results"]["x_opt"])

        # Evaluate LE and GE nodes 
        root_node = evaluate_LE_and_GE_nodes(m, root_node, branch_var)

        # Add the constraint corresponding to the most favorable node to the
        #   problem
        m = add_constraint(
            m,
            root_node["params"]["branch_var"],
            root_node["params"]["sense"],
            root_node["params"]["branch_val"],
        )

        # Determine if we have met our termination criteria
        stop = check_termination(root_node["results"])
    end

    show_final_results(m, root_node["results"])
end

binary_search()

