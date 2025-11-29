import numpy as np
import pybullet as p
import pybullet_data
import time
import random

def create_random_box(position, orientation, box_half_extents=[0.05, 0.05, 0.05]):
    """
    Creates a single box with randomized physical properties.
    """
    # Randomize physical properties
    mass = random.uniform(0.1, 5.0)  # Mass in kg
    lateral_friction = random.uniform(0.1, 1.0)
    restitution = random.uniform(0.01, 0.8) # Bounciness
    
    # Create the visual and collision shapes
    box_visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_BOX,
        halfExtents=box_half_extents,
        rgbaColor=[random.random(), random.random(), random.random(), 1] # Random color
    )
    
    box_collision_shape_id = p.createCollisionShape(
        shapeType=p.GEOM_BOX,
        halfExtents=box_half_extents
    )
    
    # Create the multi-body
    box_body_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=box_collision_shape_id,
        baseVisualShapeIndex=box_visual_shape_id,
        basePosition=position,
        baseOrientation=orientation
    )
    
    # Set the randomized physics properties
    p.changeDynamics(
        box_body_id,
        -1, # Base link
        lateralFriction=lateral_friction,
        restitution=restitution
    )
    
    # Removed print statements from here to reduce console spam
    
    return box_body_id, mass, lateral_friction, restitution

def check_stack_stability(box_ids, stack_pos, box_height, tolerance=0.075): 
    """
    Check if the stack is still stable.
    Returns True if stable, False if collapsed.
    """
    for i, box_id in enumerate(box_ids):
        pos, orn = p.getBasePositionAndOrientation(box_id)
        
        # Check horizontal displacement from stack center
        horizontal_dist = np.sqrt((pos[0] - stack_pos[0])**2 + (pos[1] - stack_pos[1])**2)
        
        # Check if box has fallen significantly below expected height
        expected_z_base = box_height / 2 + i * box_height
        z_deviation = abs(pos[2] - expected_z_base)
        
        # Check orientation (boxes should be relatively upright)
        euler = p.getEulerFromQuaternion(orn)
        tilt_angle = max(abs(euler[0]), abs(euler[1]))  # Roll and pitch
        
        # Stack is unstable if any condition is violated
        if horizontal_dist > tolerance or z_deviation > (box_height * 0.75) or tilt_angle > 0.5:
            print(f"    ⚠ Stack stability check: FAILED! Box {i} deviated.")
            return False
    
    print("    ✓ Stack stability check: PASSED")
    return True

# --- MODIFIED SIMULATION FUNCTION ---
def run_drop_stacking_simulation(stack_configuration, drop_offset, drop_height):
    """
    Runs one simulation using a PRE-DEFINED stack configuration.
    
    Args:
        stack_configuration: A list of (x,y,z) positions for the initial stack.
        drop_offset: [x, y] offset from center for dropping location (meters)
        drop_height: Height above stack to drop from (meters)
    """
    
    # --- 1. Setup Environment ---
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    
    sim_dt = 0.01  # 100Hz simulation
    p.setTimeStep(sim_dt)
    p.setRealTimeSimulation(0)
    
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.resetDebugVisualizerCamera(
        cameraDistance=1.2,
        cameraYaw=45,
        cameraPitch=-30,
        cameraTargetPosition=[0.0, 0, 0.3]
    )
    
    plane_id = p.loadURDF("plane.urdf")
    
    # --- 2. Create Initial Stack from Configuration ---
    box_half_extents = [0.05, 0.05, 0.05]
    box_height = box_half_extents[2] * 2
    stack_pos = [0.0, 0.0, 0.0]  
    box_orn = p.getQuaternionFromEuler([0, 0, 0])
    
    print("  Building initial stack from pre-defined configuration...") 
    box_ids = []
    
    for i, pos in enumerate(stack_configuration):
        # Use the pre-defined position
        # create_random_box will still randomize the PHYSICS
        box_id, mass, friction, restitution = create_random_box(pos, box_orn, box_half_extents)
        box_ids.append(box_id)
        
    print(f"  ...created {len(box_ids)} cubes with new random physics.")
    
    # --- 3. Let the Stack Settle (Briefly) ---
    for step in range(100): # Just 1 second to settle
        p.stepSimulation()
        time.sleep(sim_dt)
    
    # --- 4. Create and Drop New Box ---
    # Get position of the top box *after* settling
    top_box_pos, _ = p.getBasePositionAndOrientation(box_ids[-1]) 
    
    drop_pos = [
        top_box_pos[0] + drop_offset[0], 
        top_box_pos[1] + drop_offset[1], 
        top_box_pos[2] + (box_height / 2) + drop_height 
    ]
    
    # print(f"  Dropping new cube from {drop_height:.2f}m...")
    
    new_box_id, _, _, _ = create_random_box(
        drop_pos, 
        box_orn, 
        box_half_extents
    )
    all_boxes = box_ids + [new_box_id]
    
    # --- 5. Run Simulation for Fixed Time ---
    observe_duration_steps = 1000  # 10 seconds of observation
    
    for step in range(observe_duration_steps):
        p.stepSimulation()
        time.sleep(sim_dt)
    
    # --- 6. Final Status Check ---
    print("  Checking final state...")
    final_stable = check_stack_stability(all_boxes, stack_pos, box_height)
    
    if final_stable:
        print("  ✅ EPISODE RESULT: Stable")
    else:
        print("  ❌ EPISODE RESULT: Collapsed")
    
    time.sleep(1) # Shorter pause to speed up the experiment
    p.disconnect()
    return final_stable # Return the final status

# --- NEW MAIN EXECUTION BLOCK ---
if __name__ == "__main__":
    
    num_scenarios = 1
    num_episodes_per_scenario = 50
    stack_height = 3
    
    print("\n" + "="*70)
    print("Stacking Experiment: Same Geometry, Different Physics".center(70))
    print("="*70)
    print(f"Running {num_scenarios} scenarios.")
    print(f"Each scenario has a unique stack geometry.")
    print(f"Each scenario is run {num_episodes_per_scenario} times with new random physics.")
    print("="*70 + "\n")

    # --- 1. Pre-generate the 5 Scenarios (Stack Configurations) ---
    scenarios = []
    box_height = 0.1 # (0.05 * 2)
    placement_jitter = 0.025 # 2.5cm jitter
    stack_center = [0.0, 0.0]
    
    print(f"Generating {num_scenarios} unique stack configurations...")
    for s in range(num_scenarios):
        configuration = []
        for i in range(stack_height):
            z = box_height / 2 + i * box_height
            
            # Add random jitter to x and y
            jitter_x = random.uniform(-placement_jitter, placement_jitter) 
            jitter_y = random.uniform(-placement_jitter, placement_jitter) 
            
            if i == 0: # First box is always centered
                jitter_x, jitter_y = 0.0, 0.0
                
            pos = [stack_center[0] + jitter_x, stack_center[1] + jitter_y, z] 
            configuration.append(pos)
        scenarios.append(configuration)
    print("✓ Scenarios generated.\n")

    # --- 2. Run the Experiment ---
    all_scenario_results = []

    for s_idx, stack_config in enumerate(scenarios):
        print(f"\n{'#'*70}")
        print(f"SCENARIO {s_idx + 1} / {num_scenarios}".center(70))
        print(f"{'#'*70}")
        
        scenario_successes = 0
        
        for e_idx in range(num_episodes_per_scenario):
            print(f"\n--- Episode {e_idx + 1} / {num_episodes_per_scenario} (Scenario {s_idx+1}) ---")
            
            # Drop parameters
            drop_offset = [random.uniform(-0.03, 0.03), random.uniform(-0.03, 0.03)]
            drop_height = 0.1
            
            # Run the simulation with the *same* stack_config
            # but new physics will be generated inside the function
            success = run_drop_stacking_simulation(
                stack_configuration=stack_config,
                drop_offset=drop_offset,
                drop_height=drop_height
            )
            
            if success:
                scenario_successes += 1
            
            time.sleep(0.1) # Brief pause between episodes
        
        # Store results for this scenario
        all_scenario_results.append(scenario_successes)
        print(f"\n{'='*40}")
        print(f"SCENARIO {s_idx + 1} SUMMARY")
        print(f"Stable:   {scenario_successes} / {num_episodes_per_scenario}")
        print(f"Collapse: {num_episodes_per_scenario - scenario_successes} / {num_episodes_per_scenario}")
        print(f"Stability Rate: {100 * scenario_successes / num_episodes_per_scenario:.1f}%")
        print(f"{'='*40}")

    
    # --- 3. Final Summary ---
    print("\n" + "="*70)
    print("OVERALL EXPERIMENT SUMMARY".center(70))
    print("="*70)
    print("Stability results for each scenario (out of 10 episodes):\n")
    
    for i, successes in enumerate(all_scenario_results):
        rate = 100 * successes / num_episodes_per_scenario
        print(f"  Scenario {i+1}: {successes} / 10 stable ({rate:.1f}%)")
        
    print("\nThis shows that even with the *exact same* initial cube positions,")
    print("random variations in mass, friction, and restitution")
    print("lead to different outcomes!")
    print("="*70)