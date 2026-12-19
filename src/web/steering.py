def steer_click(simulation, trigger, click, selected_id):
    """Applies one steering action and returns the selected robot id."""
    if trigger == "btn-steer-clear":
        if selected_id is not None:
            simulation.set_robot_manual(selected_id, False)
        return None
    if trigger == "btn-steer-mode" and selected_id is not None:
        steer = simulation.robot_steer(selected_id)
        if steer is not None:
            simulation.set_robot_manual(selected_id, not steer["manual"])
        return selected_id
    if trigger == "btn-steer-pick" and selected_id is not None:
        simulation.manual_pick(selected_id)
        return selected_id
    if trigger == "btn-steer-drop" and selected_id is not None:
        simulation.manual_drop(selected_id)
        return selected_id
    if trigger != "warehouse-graph" or not click:
        return selected_id
    data = click["points"][0].get("customdata")
    if isinstance(data, (list, tuple)):
        steer = simulation.robot_steer(selected_id)
        if steer is not None and steer["manual"]:
            simulation.set_robot_target(selected_id, (int(data[0]), int(data[1])))
        return selected_id
    if data is None:
        return selected_id
    robot_id = int(data)
    if selected_id is not None and robot_id != selected_id:
        simulation.set_robot_manual(selected_id, False)
    return robot_id
