import heapq
import numpy as np


def reduce_matrix(matrix: np.ndarray):
    """
    Reduce a matrix by subtracting row minima and column minima.
    Returns:
        reduced_matrix (np.ndarray)
        reduction_cost (float): sum of all reductions (lower bound contribution)
    """
    reduced = matrix.astype(float).copy()
    reduction_cost = 0.0

    # Row reduction
    for i in range(reduced.shape[0]):
        row = reduced[i]
        finite_vals = row[np.isfinite(row)]
        if finite_vals.size > 0:
            row_min = np.min(finite_vals)
            if row_min > 0:
                reduced[i] -= row_min
                reduction_cost += row_min

    # Column reduction
    for j in range(reduced.shape[1]):
        col = reduced[:, j]
        finite_vals = col[np.isfinite(col)]
        if finite_vals.size > 0:
            col_min = np.min(finite_vals)
            if col_min > 0:
                reduced[:, j] -= col_min
                reduction_cost += col_min

    return reduced, reduction_cost


def branch_and_bound(cost_matrix: np.ndarray, show_steps: bool = False):
    """
    Solve the Assignment Problem using Branch and Bound (Best-First Search with heapq).

    Args:
        cost_matrix (np.ndarray): n x n cost matrix
        show_steps (bool): if True, prints intermediate node exploration details

    Returns:
        best_assignment (list of tuple): [(agent, task), ...]
        best_cost (float): minimum total cost
    """
    n = cost_matrix.shape[0]
    original = cost_matrix.astype(float).copy()
    best_cost = float("inf")
    best_assignment = None
    node_counter = 0  # tie-breaker for heap entries
    inf = float("inf")

    # Initial matrix reduction for root lower bound
    root_matrix, root_reduction = reduce_matrix(original)

    # Heap element:
    # (lower_bound, tie_breaker, level, reduced_matrix, assignment, used_tasks, real_cost)
    pq = []
    heapq.heappush(
        pq,
        (root_reduction, node_counter, 0, root_matrix, [], set(), 0.0),
    )
    node_counter += 1

    while pq:
        lb, _, level, matrix_state, assignment, used_tasks, real_cost = heapq.heappop(pq)

        # Pruning by lower bound
        if lb >= best_cost:
            if show_steps:
                print(f"Pruned node at level {level}: LB={lb:.2f} >= best={best_cost:.2f}")
            continue

        # Complete assignment
        if level == n:
            if real_cost < best_cost:
                best_cost = real_cost
                best_assignment = assignment
                if show_steps:
                    print(f"New best solution: cost={best_cost:.2f}, assignment={best_assignment}")
            continue

        agent = level

        # Branching: assign current agent to each not-yet-used task
        for task in range(n):
            if task in used_tasks:
                continue

            assign_cost = original[agent, task]
            if not np.isfinite(assign_cost):
                continue

            child_real_cost = real_cost + assign_cost
            if child_real_cost >= best_cost:
                if show_steps:
                    print(
                        f"Pruned child {agent}->{task}: "
                        f"real cost {child_real_cost:.2f} >= best {best_cost:.2f}"
                    )
                continue

            # Copy matrix state for this branch (numpy copy required)
            child_matrix = matrix_state.copy()

            # Mark constraints with INF:
            # - whole assigned row
            # - whole assigned column
            # - reverse edge to avoid simple cycle
            child_matrix[agent, :] = inf
            child_matrix[:, task] = inf
            if level + 1 < n:
                child_matrix[task, agent] = inf

            # Reduce child matrix and compute child lower bound
            reduced_child_matrix, extra_reduction = reduce_matrix(child_matrix)
            child_lb = child_real_cost + extra_reduction

            # Pruning by bound
            if child_lb >= best_cost:
                if show_steps:
                    print(
                        f"Pruned child {agent}->{task}: "
                        f"LB={child_lb:.2f} >= best {best_cost:.2f}"
                    )
                continue

            child_assignment = assignment + [(agent, task)]
            child_used_tasks = used_tasks | {task}

            if show_steps:
                print(
                    f"Expanded child: level={level + 1}, assign {agent}->{task}, "
                    f"real={child_real_cost:.2f}, LB={child_lb:.2f}"
                )

            heapq.heappush(
                pq,
                (
                    child_lb,
                    node_counter,
                    level + 1,
                    reduced_child_matrix,
                    child_assignment,
                    child_used_tasks,
                    child_real_cost,
                ),
            )
            node_counter += 1

    return best_assignment, best_cost


def main():
    print("=== Assignment Problem Solver (Branch and Bound) ===")

    # Input size
    while True:
        try:
            n = int(input("Enter number of agents/tasks (n): ").strip())
            if n <= 0:
                print("n must be a positive integer.")
                continue
            break
        except ValueError:
            print("Invalid input. Please enter a valid integer.")

    # Input matrix
    print(f"\nEnter the {n}x{n} cost matrix row by row.")
    print("Use space-separated numbers (e.g., 9 2 7 8).")
    matrix_rows = []

    for i in range(n):
        while True:
            row_input = input(f"Row {i + 1}: ").strip()
            parts = row_input.split()
            if len(parts) != n:
                print(f"Please enter exactly {n} values.")
                continue
            try:
                row = [float(x) for x in parts]
            except ValueError:
                print("Invalid row. Please enter numeric values only.")
                continue

            if any(np.isnan(v) for v in row):
                print("NaN is not allowed. Please enter valid numeric values.")
                continue

            matrix_rows.append(row)
            break

    cost_matrix = np.array(matrix_rows, dtype=float)

    # Optional intermediate steps
    show_steps = False
    while True:
        choice = input("\nShow intermediate branching/bounding steps? (y/n): ").strip().lower()
        if choice in ("y", "yes"):
            show_steps = True
            break
        if choice in ("n", "no"):
            show_steps = False
            break
        print("Please enter 'y' or 'n'.")

    # Solve
    assignment, min_cost = branch_and_bound(cost_matrix, show_steps=show_steps)

    # Output
    print("\n=== Result ===")
    if assignment is None or not np.isfinite(min_cost):
        print("No feasible assignment found.")
        return

    print("Optimal assignment (Agent -> Task):")
    for agent, task in assignment:
        print(f"  Agent {agent + 1} -> Task {task + 1}")

    if float(min_cost).is_integer():
        print(f"Minimum total cost: {int(min_cost)}")
    else:
        print(f"Minimum total cost: {min_cost:.2f}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExecution interrupted by user.")
    except Exception as exc:
        print(f"\nUnexpected error: {exc}")
    finally:
        input("\nPress Enter to exit...")
