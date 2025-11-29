#!/usr/bin/env python3
"""
PyBullet simulation of cube stacking with Kubric-style data export.

This script runs scenarios of dropping a cube onto a pre-built stack.
For each episode, it saves:
1.  A 'phases_dict.pkl' with static point cloud and mesh data for the cubes.
2.  A series of '<frame>.h5' files with the per-frame position and rotation
    of every cube in the scene.
3.  An 'actions.pkl' file containing the drop_offset and drop_height for
    that episode.
"""

import numpy as np
import pybullet as p
import pybullet_data
import time
import random
import os
import pickle
import h5py
import logging
import trimesh  # We need this for mesh processing
from typing import Dict, List, Tuple, Any

# --- Setup Logging ---
logging.basicConfig(level=logging.INFO)

# --- Constants for Data Generation (from your Kubric script) ---
POINT_CLOUD_SIZE = 1000
POINT_SPACING = 0.05
BOX_HALF_EXTENTS = [0.05, 0.05, 0.05]
BOX_HEIGHT = BOX_HALF_EXTENTS[2] * 2

# =============================================================================
# HELPER FUNCTIONS (Borrowed from your Kubric Script)
# =============================================================================

def store_data(names: List[str], data: List[Any], filename: str) -> None:
    """Store data in HDF5 format."""
    with h5py.File(filename, 'w') as f:
        for i, name in enumerate(names):
            f.create_dataset(name, data=data[i])

def voxelize(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Voxelize point cloud to ensure even distribution."""
    points_vox = np.floor(points / voxel_size)
    _, indices = np.unique(points_vox, return_index=True, axis=0)
    return indices

def sample_points_on_mesh(vertices: np.ndarray, faces: np.ndarray, n_points: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample points on a mesh surface with area-weighted sampling."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    samples, face_indices = trimesh.sample.sample_surface(mesh, n_points)
    normals = mesh.face_normals[face_indices]
    return samples, normals, face_indices

def mesh_to_point_cloud(mesh: trimesh.Trimesh, num_points: int, spacing: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert trimesh object to point cloud.
    Returns points, normals, face_indices, vertices, and faces.
    """
    vertices = np.array(mesh.vertices)
    faces = np.array(mesh.faces)
    
    # Oversample to ensure we have enough after voxelization
    samples, normals, face_indices = sample_points_on_mesh(vertices, faces, int(10 * num_points))
    
    # Voxelize
    idx = voxelize(samples, voxel_size=spacing)
    samples = samples[idx]
    normals = normals[idx]
    face_indices = face_indices[idx]
    
    # If still not enough points, resample without voxelization (rare)
    if samples.shape[0] < num_points:
        logging.warning("Voxelization resulted in too few points. Resampling directly.")
        samples, normals, face_indices = sample_points_on_mesh(vertices, faces, num_points)
        
    # Truncate to desired number
    if samples.shape[0] > num_points:
        indices = np.random.choice(samples.shape[0], num_points, replace=False)
        samples = samples[indices]
        normals = normals[indices]
        face_indices = face_indices[indices]
        
    return samples, normals, face_indices, vertices, faces

# =============================================================================
# PYBULLET SIMULATION FUNCTIONS (Modified for Data Logging)
# =============================================================================

def create_random_box(position, orientation):
    """
    Creates a single box with randomized physical properties.
    NOTE: This function no longer prints to console to reduce spam.
    """
    mass = random.uniform(0.1, 2.0)
    lateral_friction = random.uniform(0.2, 1.0)
    restitution = random.uniform(0.0, 0.7)
    
    box_visual_shape_id = p.createVisualShape(
        shapeType=p.GEOM_BOX,
        halfExtents=BOX_HALF_EXTENTS,
        rgbaColor=[random.random(), random.random(), random.random(), 1]
    )
    box_collision_shape_id = p.createCollisionShape(
        shapeType=p.GEOM_BOX,
        halfExtents=BOX_HALF_EXTENTS
    )
    box_body_id = p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=box_collision_shape_id,
        baseVisualShapeIndex=box_visual_shape_id,
        basePosition=position,
        baseOrientation=orientation
    )
    p.changeDynamics(
        box_body_id, -1,
        lateralFriction=lateral_friction,
        restitution=restitution
    )
    return box_body_id

def check_stack_stability(box_ids, stack_pos, tolerance=0.075): 
    """Check if the stack is still stable."""
    for i, box_id in enumerate(box_ids):
        pos, orn = p.getBasePositionAndOrientation(box_id)
        horizontal_dist = np.sqrt((pos[0] - stack_pos[0])**2 + (pos[1] - stack_pos[1])**2)
        expected_z_base = BOX_HEIGHT / 2 + i * BOX_HEIGHT
        z_deviation = abs(pos[2] - expected_z_base)
        euler = p.getEulerFromQuaternion(orn)
        tilt_angle = max(abs(euler[0]), abs(euler[1]))
        
        if horizontal_dist > tolerance or z_deviation > (BOX_HEIGHT * 0.75) or tilt_angle > 0.5:
            logging.info(f"    ⚠ Stack stability check: FAILED! Box {i} deviated.")
            return False
    logging.info("    ✓ Stack stability check: PASSED")
    return True

# --- MODIFIED SIMULATION FUNCTION ---
def run_drop_stacking_simulation(
    output_dir: str,
    stack_configuration: List[np.ndarray], 
    drop_offset: List[float], 
    drop_height: float,
    sim_dt: float = 0.01,
    observe_duration_steps: int = 1000
    ):
    """
    Runs one simulation using a PRE-DEFINED stack configuration
    and saves all data to the output_dir.
    """
    
    # --- 0. Create Output Directory ---
    os.makedirs(output_dir, exist_ok=True)
    
    # --- 1. Setup Environment ---
    physicsClient = p.connect(p.GUI) # Use p.DIRECT for faster non-visual generation
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.setTimeStep(sim_dt)
    p.setRealTimeSimulation(0)
    
    # Camera (optional, but good for GUI mode)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
    p.resetDebugVisualizerCamera(1.2, 45, -30, [0, 0, 0.3])
    
    p.loadURDF("plane.urdf")
    
    # --- 2. Generate Static Data (phases_dict.pkl) ---
    logging.info(f"  Generating static data for {output_dir}...")
    
    # Create a single canonical trimesh box
    canonical_box_mesh = trimesh.primitives.Box(extents=[d * 2 for d in BOX_HALF_EXTENTS])
    
    # Sample point cloud from this mesh
    points, normals, face_idx, verts, faces = mesh_to_point_cloud(
        canonical_box_mesh, POINT_CLOUD_SIZE, POINT_SPACING
    )
    
    # <--- MODIFIED: Calculate number of *saved* frames
    num_saved_frames = observe_duration_steps // 10
    
    n_objects = len(stack_configuration) + 1  # Stack + 1 dropped cube
    n_particles = n_objects * POINT_CLOUD_SIZE
    
    # Build instance indices
    instance_idx = [i * POINT_CLOUD_SIZE for i in range(n_objects + 1)]
    instance = list(range(n_objects))

    # All objects are the same, so we just replicate the *reference* to the mesh data
    phases_dict = {
        "instance_idx": instance_idx,
        "instance": instance,
        "time_step": num_saved_frames, # <--- MODIFIED: Use num_saved_frames
        "n_objects": n_objects,
        "n_particles": n_particles,
        "obj_points": [points], # Only store the *one* unique point cloud
        "obj_normals": [normals],
        "face_idx": [face_idx],
        "verts": [verts],
        "faces": [faces],
        "dt": sim_dt * 10 # <--- MODIFIED: The dt *between saved frames* is 10x
    }
    
    with open(os.path.join(output_dir, 'phases_dict.pkl'), "wb") as pf:
        pickle.dump(phases_dict, pf)

    # --- 3. Save Action Data ---
    actions_dict = {
        "drop_offset": drop_offset,
        "drop_height": drop_height
    }
    with open(os.path.join(output_dir, 'actions.pkl'), "wb") as pf:
        pickle.dump(actions_dict, pf)

    # --- 4. Create Initial Stack from Configuration ---
    logging.info("  Building initial stack from configuration...")
    box_orn = p.getQuaternionFromEuler([0, 0, 0])
    box_ids = []
    
    for i, pos in enumerate(stack_configuration):
        box_id = create_random_box(pos, box_orn)
        box_ids.append(box_id)
        
    # --- 5. Let the Stack Settle (Briefly) ---
    for _ in range(100): # 1 second settle
        p.stepSimulation()
    
    # --- 6. Create and Drop New Box ---
    top_box_pos, _ = p.getBasePositionAndOrientation(box_ids[-1]) 
    drop_pos = [
        top_box_pos[0] + drop_offset[0], 
        top_box_pos[1] + drop_offset[1], 
        top_box_pos[2] + (BOX_HEIGHT / 2) + drop_height 
    ]
    
    new_box_id = create_random_box(drop_pos, box_orn)
    all_boxes = box_ids + [new_box_id]
    
    # --- 7. Run Simulation and Save Dynamic Data (<frame>.h5) ---
    logging.info(f"  Running simulation for {observe_duration_steps} steps, saving every 10th frame...") # <--- MODIFIED log
    
    for step in range(observe_duration_steps):
        p.stepSimulation()
        if p.getConnectionInfo()["connectionMethod"] == p.GUI:
             time.sleep(sim_dt)
        
        # <--- MODIFIED: Only save data on the 10th step ---
        if step % 10 == 0:
            positions = []
            rotations = []
            
            for box_id in all_boxes:
                pos, orn = p.getBasePositionAndOrientation(box_id)
                
                # Reorder quaternion from PyBullet (x,y,z,w) to Kubric (w,x,y,z)
                rot_kubric_order = np.array([orn[3], orn[0], orn[1], orn[2]])
                
                positions.append(np.array(pos))
                rotations.append(rot_kubric_order)
            
            # Convert lists to stacked numpy arrays
            positions_np = np.array(positions)
            rotations_np = np.array(rotations)
            
            # <--- MODIFIED: Save with a sequential frame index (0, 1, 2...)
            frame_index = step // 10
            data_names = ['obj_positions', 'obj_rotations']
            data = [positions_np, rotations_np]
            store_data(data_names, data, os.path.join(output_dir, f"{frame_index}.h5"))
    
    # --- 8. Final Status Check & Cleanup ---
    logging.info("  Checking final state...")
    stack_pos = [0.0, 0.0] # Center
    final_stable = check_stack_stability(all_boxes, stack_pos)
    
    if final_stable:
        logging.info("  ✅ EPISODE RESULT: Stable")
    else:
        logging.info("  ❌ EPISODE RESULT: Collapsed")
    
    if p.getConnectionInfo()["connectionMethod"] == p.GUI:
        time.sleep(1) # Pause to see final state in GUI
    
    p.disconnect()
    return final_stable

# =============================================================================
# MAIN EXECUTION BLOCK
# =============================================================================
if __name__ == "__main__":
    
    BASE_OUTPUT_DIR = "stacking_data_output"
    NUM_SCENARIOS = 1
    NUM_EPISODES_PER_SCENARIO = 200
    STACK_HEIGHT = 4
    
    # Simulation parameters
    SIM_DT = 0.01
    OBSERVE_STEPS = 500 # <--- This is the 500 steps you wanted
    
    # We will observe for 500 steps, and save every 10th step.
    # Total saved frames per episode = 500 // 10 = 50

    print("\n" + "="*70)
    print("PyBullet Stacking Experiment with Kubric Data Export".center(70))
    print("="*70)
    print(f"Base output directory: {BASE_OUTPUT_DIR}")
    print(f"Scenarios: {NUM_SCENARIOS}, Episodes/Scenario: {NUM_EPISODES_PER_SCENARIO}")
    print(f"Observation Steps: {OBSERVE_STEPS} (Saving every 10th step)")
    print(f"Total Saved Frames: {OBSERVE_STEPS // 10}")
    print("="*70 + "\n")

    # --- 1. Pre-generate the 5 Scenarios (Stack Configurations) ---
    scenarios = []
    placement_jitter = 0.025 # 2.5cm jitter
    stack_center = [0.0, 0.0]
    
    logging.info(f"Generating {NUM_SCENARIOS} unique stack configurations...")
    for s in range(NUM_SCENARIOS):
        configuration = []
        for i in range(STACK_HEIGHT):
            z = BOX_HEIGHT / 2 + i * BOX_HEIGHT
            jitter_x = random.uniform(-placement_jitter, placement_jitter) 
            jitter_y = random.uniform(-placement_jitter, placement_jitter) 
            if i == 0: # First box is always centered
                jitter_x, jitter_y = 0.0, 0.0
                
            pos = [stack_center[0] + jitter_x, stack_center[1] + jitter_y, z] 
            configuration.append(np.array(pos))
        scenarios.append(configuration)
    logging.info("✓ Scenarios generated.\n")

    # --- 2. Run the Experiment ---
    all_scenario_results = []

    for s_idx, stack_config in enumerate(scenarios):
        print(f"\n{'#'*70}")
        print(f"SCENARIO {s_idx + 1} / {NUM_SCENARIOS}".center(70))
        print(f"{'#'*70}")
        
        scenario_successes = 0
        
        for e_idx in range(NUM_EPISODES_PER_SCENARIO):
            print(f"\n--- Episode {e_idx + 1} / {NUM_EPISODES_PER_SCENARIO} (Scenario {s_idx+1}) ---")
            
            # Define output path for this specific episode
            episode_output_dir = os.path.join(BASE_OUTPUT_DIR, f"scenario_{s_idx+1}", f"episode_{e_idx+1}")
            
            # Drop parameters
            drop_offset = [random.uniform(-0.03, 0.03), random.uniform(-0.03, 0.03)]
            drop_height = 0.2
            
            success = run_drop_stacking_simulation(
                output_dir=episode_output_dir,
                stack_configuration=stack_config,
                drop_offset=drop_offset,
                drop_height=drop_height,
                sim_dt=SIM_DT,
                observe_duration_steps=OBSERVE_STEPS
            )
            
            if success:
                scenario_successes += 1
        
        all_scenario_results.append(scenario_successes)
        print(f"\n{'='*40}")
        print(f"SCENARIO {s_idx + 1} SUMMARY")
        print(f"Stability Rate: {100 * scenario_successes / NUM_EPISODES_PER_SCENARIO:.1f}%")
        print(f"{'='*40}")

    
    # --- 3. Final Summary ---
    print("\n" + "="*70)
    print("OVERALL EXPERIMENT SUMMARY".center(70))
    print("="*70)
    print("Stability results for each scenario (out of 10 episodes):\n")
    
    for i, successes in enumerate(all_scenario_results):
        rate = 100 * successes / NUM_EPISODES_PER_SCENARIO
        print(f"  Scenario {i+1}: {successes} / {NUM_EPISODES_PER_SCENARIO} stable ({rate:.1f}%)")
        
    print(f"\nData saved to '{BASE_OUTPUT_DIR}'")
    print("="*70)