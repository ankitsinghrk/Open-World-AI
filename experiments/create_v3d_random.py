from pathlib import Path

source = Path("experiments/open_world_causal_dqn_pilot_v3c.py")
target = Path("experiments/open_world_causal_dqn_pilot_v3d_random.py")

if not source.is_file():
    raise FileNotFoundError(source)

if target.exists():
    raise FileExistsError(
        f"Target already exists; refusing to overwrite: {target}"
    )

text = source.read_text(encoding="utf-8")

def replace_once(old, new, description):
    global text
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"{description}: expected exactly 1 occurrence, found {count}"
        )
    text = text.replace(old, new, 1)
    print(f"PATCH PASS: {description}")


replace_once(
    '"""Causal DQN pilot for resource-bounded continual learning.\n\nPilot ID: CDQN-PILOT-01-V3\n',
    '"""Random-feasible policy control for resource-bounded continual learning.\n\nPilot ID: CDQN-PILOT-01-V3D-RANDOM\n',
    "Independent experiment description"
)

replace_once(
    'PILOT_ID = "CDQN-PILOT-01-V3C"',
    'PILOT_ID = "CDQN-PILOT-01-V3D-RANDOM"',
    "Independent pilot identifier"
)

replace_once(
    '    torch.set_num_threads(1)\n',
    '    torch.set_num_threads(1)\n'
    '    # Dedicated RNG: action selection does not consume global RNG state.\n'
    '    action_rng = random.Random(args.seed + 104729)\n',
    "Independent action-selection RNG"
)

replace_once(
    '    if args.policy == "fixed_reference" and args.force_first_learning_action:\n'
    '        raise ValueError(\n'
    '            "--force-first-learning-action is only valid for the DQN policy"\n'
    '        )',
    '    if args.policy != "dqn" and args.force_first_learning_action:\n'
    '        raise ValueError(\n'
    '            "--force-first-learning-action is only valid for the DQN policy"\n'
    '        )',
    "Smoke-action safeguard"
)

replace_once(
    '        current_state = None\n'
    '        current_mask = None\n'
    '        if args.policy == "dqn":\n'
    '            current_resources = resources.get_resources()\n'
    '            state_started = time.perf_counter()\n'
    '            current_state = build_pilot_state(\n'
    '                environment, raw_features, scaled_features,\n'
    '                current_resources, history[-HISTORY_SIZE:],\n'
    '            )\n'
    '            timing_totals["state_construction_seconds"] += (\n'
    '                time.perf_counter() - state_started\n'
    '            )\n'
    '            current_mask = build_pilot_action_mask(\n'
    '                environment, action_manager, memory\n'
    '            )',
    '        current_state = None\n'
    '        current_mask = None\n'
    '        if args.policy == "dqn":\n'
    '            current_resources = resources.get_resources()\n'
    '            state_started = time.perf_counter()\n'
    '            current_state = build_pilot_state(\n'
    '                environment, raw_features, scaled_features,\n'
    '                current_resources, history[-HISTORY_SIZE:],\n'
    '            )\n'
    '            timing_totals["state_construction_seconds"] += (\n'
    '                time.perf_counter() - state_started\n'
    '            )\n'
    '            current_mask = build_pilot_action_mask(\n'
    '                environment, action_manager, memory\n'
    '            )\n'
    '        elif args.policy == "random_feasible":\n'
    '            current_mask = build_pilot_action_mask(\n'
    '                environment, action_manager, memory\n'
    '            )',
    "Random policy uses the exact V3C pilot action mask"
)

replace_once(
    '        else:\n'
    '            epsilon_now = None\n'
    '            selected = build_fixed_reference_action(\n'
    '                action_manager=action_manager,\n'
    '                memory=memory,\n'
    '                step_index=step_number,\n'
    '                label_positions=fixed_label_positions,\n'
    '                compute_positions=fixed_compute_positions,\n'
    '                action_lookup=action_lookup,\n'
    '            )',
    '        elif args.policy == "random_feasible":\n'
    '            epsilon_now = None\n'
    '            feasible_action_indices = [\n'
    '                index\n'
    '                for index, feasible in enumerate(current_mask)\n'
    '                if feasible\n'
    '            ]\n'
    '            if not feasible_action_indices:\n'
    '                raise RuntimeError("No feasible actions for random policy")\n'
    '            selected_index = action_rng.choice(feasible_action_indices)\n'
    '            selected = {\n'
    '                "action_index": selected_index,\n'
    '                "action": action_manager.get_action(selected_index + 1),\n'
    '            }\n'
    '        else:\n'
    '            epsilon_now = None\n'
    '            selected = build_fixed_reference_action(\n'
    '                action_manager=action_manager,\n'
    '                memory=memory,\n'
    '                step_index=step_number,\n'
    '                label_positions=fixed_label_positions,\n'
    '                compute_positions=fixed_compute_positions,\n'
    '                action_lookup=action_lookup,\n'
    '            )',
    "Uniform random feasible-action selection"
)

replace_once(
    '        if args.policy == "dqn":\n'
    '            selected_index = selected.get("action_index")\n'
    '\n'
    '            if (\n'
    '                type(selected_index) is not int\n'
    '                or not 0 <= selected_index < 24\n'
    '                or not current_mask[selected_index]\n'
    '            ):\n'
    '                raise RuntimeError(\n'
    '                    "DQN selected an action prohibited by the V3B pilot mask"\n'
    '                )\n'
    '\n'
    '            expected_action = action_manager.get_action(selected_index + 1)\n'
    '            if action != expected_action:\n'
    '                raise RuntimeError(\n'
    '                    "DQN selected action does not match its action index"\n'
    '                )',
    '        if args.policy in ("dqn", "random_feasible"):\n'
    '            selected_index = selected.get("action_index")\n'
    '\n'
    '            if (\n'
    '                type(selected_index) is not int\n'
    '                or not 0 <= selected_index < 24\n'
    '                or not current_mask[selected_index]\n'
    '            ):\n'
    '                raise RuntimeError(\n'
    '                    "Policy selected an action prohibited by the pilot mask"\n'
    '                )\n'
    '\n'
    '            expected_action = action_manager.get_action(selected_index + 1)\n'
    '            if action != expected_action:\n'
    '                raise RuntimeError(\n'
    '                    "Selected action does not match its action index"\n'
    '                )',
    "Selected-action feasibility validation"
)

replace_once(
    '        "policy": args.policy,\n'
    '        "compute_credits_requested": args.compute_credits,',
    '        "policy": args.policy,\n'
    '        "policy_definition": (\n'
    '            "Uniform random selection from the currently feasible joint-action set; "\n'
    '            "no value function or policy learning."\n'
    '        ),\n'
    '        "compute_credits_requested": args.compute_credits,',
    "Policy definition in experiment metadata"
)

replace_once(
    '        "compute_state_normalization": {\n'
    '            "initial_budget": run_initial_compute_budget,\n'
    '            "formula": "remaining_compute / run_initial_compute_budget",\n'
    '            "state_dimension": state_encoder.state_dim,\n'
    '        },',
    '        "compute_state_normalization": None,',
    "No unused DQN state claim in random-policy metadata"
)

replace_once(
    '        "epsilon_schedule": {\n'
    '            "start": args.epsilon_start,\n'
    '            "end": args.epsilon_end,\n'
    '            "shape": "linear over full untruncated stream",\n'
    '            "schedule_total_steps": full_stream_length,\n'
    '        },',
    '        "epsilon_schedule": None,\n'
    '        "action_selection_rng": {\n'
    '            "algorithm": "Python random.Random (Mersenne Twister)",\n'
    '            "seed": args.seed + 104729,\n'
    '            "sampling": "uniform over feasible joint-action indices",\n'
    '            "independent_of_global_random_state": True,\n'
    '        },',
    "Reproducible random-policy metadata"
)

replace_once(
    '        "validation_protocol": (\n'
    '            "Per-batch 10% stratified subset of the 80% stream pool. "\n'
    '            "Macro-F1 is evaluated before and after each action; its delta "\n'
    '            "contributes to DQN reward. Validation labels are not exposed to "\n'
    '            "the label provider or task-learner optimizer. Repeated feedback "\n'
    '            "within each batch creates adaptive overfitting/model-selection risk."\n'
    '        ),',
    '        "validation_protocol": (\n'
    '            "Per-batch 10% stratified subset of the 80% stream pool. "\n'
    '            "Macro-F1 is evaluated before and after each action. The delta is "\n'
    '            "recorded for analysis but is not used for random action selection. "\n'
    '            "Validation labels are not exposed to the label provider or "\n'
    '            "task-learner optimizer."\n'
    '        ),',
    "Accurate validation protocol for non-learning policy"
)

replace_once(
    '            "Validation macro-F1 changes contribute to DQN reward; repeated per-batch feedback may cause adaptive overfitting.",',
    '            "Validation macro-F1 changes are recorded for analysis and do not influence random action selection.",',
    "Accurate experiment note"
)

replace_once(
    '    parser = argparse.ArgumentParser(description="Run CDQN-PILOT-01-V3 policy comparison")',
    '    parser = argparse.ArgumentParser(description="Run V3D random-feasible policy control")',
    "Dedicated runner description"
)

replace_once(
    '        choices=("dqn", "fixed_reference"),\n        default="dqn",',
    '        choices=("random_feasible",),\n        default="random_feasible",',
    "Restrict runner to the random-feasible policy"
)

replace_once(
    '        "--output-dir", default="experiments/results/policy_comparison_v1"',
    '        "--output-dir", default="experiments/results/v3d_random_feasible_v1"',
    "Independent results directory"
)

target.write_text(text, encoding="utf-8")
print(f"\nCREATED: {target}")
print("Original V3C file was not modified.")
