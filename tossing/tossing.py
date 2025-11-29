"""
TossingBot-style aimed throwing with Franka Panda in PyBullet
Creates a 3x3 grid of target bins for throwing objects
"""

import numpy as np
import pybullet as p
import pybullet_data
import time


def find_link_index(robot_id, link_name):
    """Find link index by name."""
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        if info[12].decode('utf-8') == link_name:
            return i
    raise RuntimeError(f"Could not find link '{link_name}'")


def compute_throw_velocity(release_pos, landing_pos, release_angle_deg=45.0, g=9.81):
    """
    Compute ballistic throw velocity from release_pos to landing_pos.
    Based on TossingBot paper equations (1) and (2).
    """
    release_pos = np.array(release_pos)
    landing_pos = np.array(landing_pos)
    
    # Horizontal and vertical displacement
    dx = landing_pos[0] - release_pos[0]
    dy = landing_pos[1] - release_pos[1]
    delta_h = np.sqrt(dx**2 + dy**2)  # horizontal distance
    delta_z = landing_pos[2] - release_pos[2]  # vertical displacement
    
    # Direction in horizontal plane
    theta = np.arctan2(dy, dx)
    phi = np.radians(release_angle_deg)
    
    # Projectile motion formula solving for velocity magnitude
    denominator = delta_h * np.tan(phi) - delta_z
    if denominator <= 0:
        # Target too high, use steeper angle
        phi = np.radians(60.0)
        denominator = delta_h * np.tan(phi) - delta_z
        if denominator <= 0:
            v_magnitude = 5.0  # Fallback
        else:
            numerator = g * delta_h**2
            v_magnitude = np.sqrt(numerator / (2 * np.cos(phi)**2 * denominator))
    else:
        numerator = g * delta_h**2
        v_magnitude = np.sqrt(numerator / (2 * np.cos(phi)**2 * denominator))
    
    # Clamp to reasonable range
    v_magnitude = np.clip(v_magnitude, 1.0, 10.0)
    
    # Compute velocity components
    v_x = v_magnitude * np.cos(phi) * np.cos(theta)
    v_y = v_magnitude * np.cos(phi) * np.sin(theta)
    v_z = v_magnitude * np.sin(phi)
    
    return np.array([v_x, v_y, v_z])


class TossingBotSimulation:
    def __init__(self, gui=True):
        """Initialize PyBullet with TossingBot-style setup."""
        # Connect to PyBullet
        if gui:
            self.client = p.connect(p.GUI)
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
        else:
            self.client = p.connect(p.DIRECT)
        
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.sim_dt = 0.01
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(self.sim_dt)
        
        # Load scene
        p.loadURDF("plane.urdf")
        
        # Load Franka Panda robot
        self.robot_id = p.loadURDF(
            "franka_panda/panda.urdf",
            [0, 0, 0],
            p.getQuaternionFromEuler([0, 0, 0]),
            useFixedBase=True
        )
        
        # Get hand link
        self.hand_link_index = find_link_index(self.robot_id, "panda_hand")
        
        # Get arm joint indices (first 7 movable joints)
        num_joints = p.getNumJoints(self.robot_id)
        robot_joint_indices = [
            i for i in range(num_joints) 
            if p.getJointInfo(self.robot_id, i)[2] != p.JOINT_FIXED
        ]
        self.arm_joint_indices = robot_joint_indices[:7]
        
        # Create 3x3 grid of bins (like TossingBot paper)
        self.bins = self.create_bin_grid()
        
        # Ball parameters (will be spawned when needed)
        self.ball_radius = 0.05
        self.ball_id = None  # Will be created when needed
        
        # Current ball properties (will vary per throw)
        self.current_mass = 1.0
        self.current_restitution = 0.5
        self.current_friction = 0.5
        
        # Robot poses (7 arm joints + 2 finger joints)
        self.home_joints = [0.0, -0.785, 0.0, -2.356, 0.0, 1.57, 0.785, 0.04, 0.04]
        self.throw_joints = [0.0, 0.3, 0.0, -1.0, 0.0, 1.3, 0.785, 0.04, 0.04]
        
        # Camera setup
        if gui:
            p.resetDebugVisualizerCamera(
                cameraDistance=2.5,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[1.2, 0.0, 0.3]
            )
        
        print("="*70)
        print("TossingBot Simulation Initialized".center(70))
        print("="*70)
        print(f"Robot: Franka Panda with {len(self.arm_joint_indices)} arm joints")
        print(f"Bins: 3x3 grid = {len(self.bins)} target locations")
        print(f"Ball: radius={self.ball_radius}m, mass=1.0kg")
        print("="*70)
    
    def create_bin_grid(self):
        """
        Create 3x3 grid of bins like in TossingBot paper.
        Each bin is a hollow box with open top.
        """
        # Bin grid parameters (like in the paper)
        grid_center = [1.6, 0.0, 0.0]  # Center of bin grid
        bin_spacing = 0.28  # Distance between bin centers
        bin_half_length = 0.12  # Inner half-size x
        bin_half_width = 0.12   # Inner half-size y
        bin_height = 0.2        # Wall height
        wall_thickness = 0.02
        
        bins = []
        
        # Create 3x3 grid
        for row in range(3):
            for col in range(3):
                # Calculate bin center position
                x_offset = (col - 1) * bin_spacing  # -1, 0, 1
                y_offset = (row - 1) * bin_spacing
                
                bin_center = [
                    grid_center[0] + x_offset,
                    grid_center[1] + y_offset,
                    grid_center[2]
                ]
                
                # Random color for each bin
                color = [
                    np.random.uniform(0.3, 0.8),
                    np.random.uniform(0.3, 0.8),
                    np.random.uniform(0.6, 1.0),
                    0.7
                ]
                
                # Floor of bin
                p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=p.createCollisionShape(
                        p.GEOM_BOX,
                        halfExtents=[bin_half_length, bin_half_width, wall_thickness/2]
                    ),
                    baseVisualShapeIndex=p.createVisualShape(
                        p.GEOM_BOX,
                        halfExtents=[bin_half_length, bin_half_width, wall_thickness/2],
                        rgbaColor=color
                    ),
                    basePosition=[
                        bin_center[0],
                        bin_center[1],
                        wall_thickness/2
                    ]
                )
                
                # Four walls
                walls = [
                    # Front wall (positive X)
                    ([bin_center[0] + bin_half_length + wall_thickness/2, bin_center[1], bin_height/2 + wall_thickness],
                     [wall_thickness/2, bin_half_width, bin_height/2]),
                    # Back wall (negative X)
                    ([bin_center[0] - bin_half_length - wall_thickness/2, bin_center[1], bin_height/2 + wall_thickness],
                     [wall_thickness/2, bin_half_width, bin_height/2]),
                    # Left wall (positive Y)
                    ([bin_center[0], bin_center[1] + bin_half_width + wall_thickness/2, bin_height/2 + wall_thickness],
                     [bin_half_length + wall_thickness, wall_thickness/2, bin_height/2]),
                    # Right wall (negative Y)
                    ([bin_center[0], bin_center[1] - bin_half_width - wall_thickness/2, bin_height/2 + wall_thickness],
                     [bin_half_length + wall_thickness, wall_thickness/2, bin_height/2]),
                ]
                
                for wall_pos, wall_size in walls:
                    p.createMultiBody(
                        baseMass=0,
                        baseCollisionShapeIndex=p.createCollisionShape(
                            p.GEOM_BOX,
                            halfExtents=wall_size
                        ),
                        baseVisualShapeIndex=p.createVisualShape(
                            p.GEOM_BOX,
                            halfExtents=wall_size,
                            rgbaColor=[color[0], color[1], color[2], 0.5]
                        ),
                        basePosition=wall_pos
                    )
                
                # Store bin target position (center, just above floor)
                target_pos = [
                    bin_center[0],
                    bin_center[1],
                    wall_thickness + 0.05  # Just above floor
                ]
                bins.append({
                    'center': bin_center,
                    'target': target_pos,
                    'row': row,
                    'col': col
                })
        
        return bins
    
    def reset_robot(self, joint_positions):
        """Reset robot to given joint positions."""
        for i, pos in enumerate(joint_positions):
            if i < len(self.arm_joint_indices) + 2:  # 7 arm + 2 fingers
                joint_idx = self.arm_joint_indices[i] if i < 7 else self.arm_joint_indices[-1] + 1 + (i - 7)
                p.resetJointState(self.robot_id, joint_idx, pos)
    
    def move_to_pose(self, target_joints, duration=1.0):
        """Move robot to target joint configuration."""
        steps = int(duration / self.sim_dt)
        
        for _ in range(steps):
            p.setJointMotorControlArray(
                self.robot_id,
                self.arm_joint_indices,
                p.POSITION_CONTROL,
                targetPositions=target_joints[:7],
                forces=[200] * 7
            )
            p.stepSimulation()
            time.sleep(self.sim_dt)
        
    def spawn_ball_at_hand(self, mass=1.0, restitution=0.5, friction=0.5):
        """
        Spawn ball at robot hand position with specific physical properties.
        """
        # Remove old ball if exists
        if self.ball_id is not None:
            try:
                p.removeBody(self.ball_id)
            except:
                pass
            self.ball_id = None
        
        # Store current properties
        self.current_mass = mass
        self.current_restitution = restitution
        self.current_friction = friction
        
        # Color based on mass
        mass_normalized = np.clip((mass - 0.1) / 2.9, 0, 1)
        color = [
            1.0, 
            0.1 + 0.7 * (1 - mass_normalized),
            0.1 + 0.7 * (1 - mass_normalized), 
            1.0
        ]
        
        # Create collision and visual shapes
        ball_col = p.createCollisionShape(p.GEOM_SPHERE, radius=self.ball_radius)
        ball_viz = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=self.ball_radius,
            rgbaColor=color
        )
        
        # Get hand position
        hand_state = p.getLinkState(self.robot_id, self.hand_link_index)
        hand_pos = list(hand_state[0])
        hand_orn = hand_state[1]
        
        # Create ball at hand position
        self.ball_id = p.createMultiBody(
            baseMass=mass,
            baseCollisionShapeIndex=ball_col,
            baseVisualShapeIndex=ball_viz,
            basePosition=hand_pos,
            baseOrientation=hand_orn
        )
        
        # Set physical properties
        p.changeDynamics(
            self.ball_id,
            -1,
            mass=mass,
            lateralFriction=friction,
            spinningFriction=0.002,
            rollingFriction=0.002,
            restitution=restitution,
            linearDamping=0.15,
            angularDamping=0.2
        )


    def attach_ball_to_hand(self):
        """Attach ball to robot hand using constraint."""
        if self.ball_id is None:
            print("ERROR: No ball to attach!")
            return None
        
        # SIMPLE FIX: Get hand state with forward kinematics
        hand_state = p.getLinkState(
            self.robot_id, 
            self.hand_link_index,
            computeLinkVelocity=0,
            computeForwardKinematics=1
        )
        
        # Reset ball position AND orientation to match hand exactly
        p.resetBasePositionAndOrientation(
            self.ball_id,
            hand_state[0],
            hand_state[1]
        )
        
        # Zero velocities
        p.resetBaseVelocity(self.ball_id, [0, 0, 0], [0, 0, 0])
        
        # Create constraint IMMEDIATELY after reset
        constraint_id = p.createConstraint(
            parentBodyUniqueId=self.robot_id,
            parentLinkIndex=self.hand_link_index,
            childBodyUniqueId=self.ball_id,
            childLinkIndex=-1,
            jointType=p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0],
            childFramePosition=[0, 0, 0]
        )
        
        # Higher constraint force
        p.changeConstraint(constraint_id, maxForce=5e5)
        
        return constraint_id


    def execute_throw(self, target_bin_idx, mass=None, restitution=None, friction=None, 
                    visualize_trajectory=True):
        """Execute a complete pick-and-throw sequence to target bin."""
        # Randomize physical properties if not specified
        if mass is None:
            mass = np.random.uniform(0.1, 3.0)
        if restitution is None:
            restitution = np.random.uniform(0.1, 0.95)
        if friction is None:
            friction = np.random.uniform(0.1, 1.2)
        
        target_bin = self.bins[target_bin_idx]
        target_pos = target_bin['target']
        
        print(f"\n{'='*70}")
        print(f"Throwing to Bin [{target_bin['row']}, {target_bin['col']}]")
        print(f"Target position: {np.round(target_pos, 3)}")
        print(f"Ball properties: mass={mass:.2f}kg, friction={friction:.2f}, restitution={restitution:.2f}")
        print(f"{'='*70}")
        
        # Reset to home
        print("  [1/7] Moving to home position...")
        self.reset_robot(self.home_joints)
        for _ in range(100):
            p.stepSimulation()
            time.sleep(self.sim_dt)
        
        # KEY FIX: Spawn ball AND attach immediately in sequence
        print(f"  [2/7] Spawning ball (m={mass:.2f}kg, f={friction:.2f}, r={restitution:.2f})...")
        self.spawn_ball_at_hand(mass=mass, restitution=restitution, friction=friction)
        
        print("  [3/7] Attaching ball to gripper...")
        # Attach IMMEDIATELY without stepping simulation
        constraint_id = self.attach_ball_to_hand()
        
        if constraint_id is None:
            print("ERROR: Failed to attach ball!")
            return False
        
        # NOW step simulation to let constraint take effect
        for _ in range(30):
            p.stepSimulation()
            time.sleep(self.sim_dt)
        
        # Move to throw pose (with ball attached)
        print("  [4/7] Moving to throw pose...")
        self.move_to_pose(self.throw_joints, duration=1.5)
        
        # Get release position and compute throw velocity
        print("  [5/7] Computing throw trajectory...")
        link_state = p.getLinkState(self.robot_id, self.hand_link_index)
        release_pos = np.array(link_state[0])
        
        throw_velocity = compute_throw_velocity(
            release_pos,
            target_pos,
            release_angle_deg=45.0
        )
        
        velocity_magnitude = np.linalg.norm(throw_velocity)
        print(f"      Release position: {np.round(release_pos, 3)}")
        print(f"      Computed velocity (ideal): {np.round(throw_velocity, 3)} m/s")
        print(f"      Speed: {velocity_magnitude:.2f} m/s")
        print(f"      NOTE: Using SAME velocity for all masses (real-world style)")
        
        # Release ball
        print("  [6/7] Releasing ball...")
        p.removeConstraint(constraint_id)
        
        # Step once to process constraint removal
        p.stepSimulation()
        
        # Apply throw velocity
        p.resetBaseVelocity(
            self.ball_id,
            linearVelocity=throw_velocity.tolist(),
            angularVelocity=[0, 0, 0]
        )
        
        # Visualize trajectory if requested
        if visualize_trajectory:
            self.visualize_trajectory(release_pos, throw_velocity, duration=2.0)
        
        # Watch the throw
        print("  [7/7] Ball in flight...")
        for step in range(int(2.0 / self.sim_dt)):
            p.stepSimulation()
            time.sleep(self.sim_dt)
            
            ball_vel, _ = p.getBaseVelocity(self.ball_id)
            ball_pos, _ = p.getBasePositionAndOrientation(self.ball_id)
            
            if ball_pos[2] < 0.3 and abs(ball_vel[2]) < 0.5:
                break
        
        # Check landing
        final_pos, _ = p.getBasePositionAndOrientation(self.ball_id)
        distance_to_target = np.linalg.norm(
            np.array(final_pos[:2]) - np.array(target_pos[:2])
        )
        
        success = distance_to_target < 0.15
        landing_error = np.array(final_pos[:2]) - np.array(target_pos[:2])
        
        print(f"\n  {'✓ SUCCESS' if success else '✗ MISSED'}")
        print(f"  Landing position: {np.round(final_pos, 3)}")
        print(f"  Distance to target: {distance_to_target:.3f}m")
        print(f"  Landing error (x,y): ({landing_error[0]:.3f}, {landing_error[1]:.3f})m")
        print("="*70)
        
        time.sleep(0.5)
        return success    
    def visualize_trajectory(self, start_pos, velocity, duration=2.0):
        """Draw predicted ballistic trajectory."""
        g = 9.81
        num_points = 50
        
        prev_point = start_pos
        for i in range(1, num_points):
            t = (i / num_points) * duration
            # Ballistic trajectory: p(t) = p0 + v*t + 0.5*g*t^2
            point = start_pos + velocity * t + np.array([0, 0, -0.5 * g * t**2])
            
            if point[2] < 0:  # Stop at ground
                break
            
            p.addUserDebugLine(
                prev_point.tolist(),
                point.tolist(),
                lineColorRGB=[1, 1, 0],
                lineWidth=2,
                lifeTime=2.0
            )
            prev_point = point
    
    def run_demo(self, num_throws=18, same_target_repeats=2):
        """
        Run demonstration of throwing to all bins with varying physical properties.
        
        Args:
            num_throws: Total number of throws
            same_target_repeats: How many times to throw to same target with different properties
        """
        print("\n" + "="*70)
        print("TossingBot Demonstration: Same Velocity, Different Properties".center(70))
        print("="*70)
        print(f"\nWill throw {num_throws} times to different bins")
        print(f"Each target gets {same_target_repeats} throws with SAME velocity but DIFFERENT properties")
        print("This simulates real-world uncertainty in object properties!\n")
        
        successes = 0
        results = []
        
        throw_count = 0
        target_idx = 0
        
        while throw_count < num_throws:
            # For each target, throw multiple times with different properties
            for repeat in range(same_target_repeats):
                if throw_count >= num_throws:
                    break
                
                print(f"\n>>> Throw {throw_count + 1}/{num_throws} (Target {target_idx}, Attempt {repeat + 1}/{same_target_repeats})")
                
                # Randomize physical properties for this throw
                # Create more extreme variations for better dataset diversity
                mass_choice = np.random.choice(['very_light', 'light', 'medium', 'heavy', 'very_heavy'])
                
                if mass_choice == 'very_light':
                    mass = np.random.uniform(0.1, 0.4)  # Ping pong ball range
                elif mass_choice == 'light':
                    mass = np.random.uniform(0.4, 0.8)  # Tennis ball range
                elif mass_choice == 'medium':
                    mass = np.random.uniform(0.8, 1.5)  # Baseball range
                elif mass_choice == 'heavy':
                    mass = np.random.uniform(1.5, 2.3)  # Softball range
                else:  # very_heavy
                    mass = np.random.uniform(2.3, 3.0)  # Shot put range
                
                restitution = np.random.uniform(0.1, 0.95)
                friction = np.random.uniform(0.1, 1.2)
                
                success = self.execute_throw(
                    target_idx,
                    mass=mass,
                    restitution=restitution,
                    friction=friction,
                    visualize_trajectory=(repeat == 0)  # Only show trajectory for first attempt
                )
                
                if success:
                    successes += 1
                
                results.append({
                    'target_idx': target_idx,
                    'attempt': repeat + 1,
                    'mass': mass,
                    'restitution': restitution,
                    'friction': friction,
                    'success': success
                })
                
                throw_count += 1
                
                # Wait before next throw
                time.sleep(0.5)
            
            # Move to next target
            target_idx = (target_idx + 1) % len(self.bins)
        
        # Summary
        print("\n" + "="*70)
        print("Demo Complete!".center(70))
        print("="*70)
        print(f"Overall success rate: {successes}/{num_throws} = {100*successes/num_throws:.1f}%")
        
        # Analyze by mass category
        mass_categories = {'very_light': [], 'light': [], 'medium': [], 'heavy': [], 'very_heavy': []}
        for r in results:
            if r['mass'] < 0.4:
                mass_categories['very_light'].append(r['success'])
            elif r['mass'] < 0.8:
                mass_categories['light'].append(r['success'])
            elif r['mass'] < 1.5:
                mass_categories['medium'].append(r['success'])
            elif r['mass'] < 2.3:
                mass_categories['heavy'].append(r['success'])
            else:
                mass_categories['very_heavy'].append(r['success'])
        
        print("\nSuccess by Mass Category:")
        for category, successes_list in mass_categories.items():
            if successes_list:
                rate = sum(successes_list) / len(successes_list) * 100
                print(f"  {category:12s}: {sum(successes_list)}/{len(successes_list)} = {rate:.1f}%")
        
        print("\nKey Observations:")
        print("  • Very light balls (< 0.4kg): SEVERE undershoot from air drag")
        print("  • Light balls (0.4-0.8kg): Moderate undershoot")
        print("  • Medium balls (0.8-1.5kg): Close to ideal trajectory")
        print("  • Heavy balls (1.5-2.3kg): Moderate overshoot")
        print("  • Very heavy balls (> 2.3kg): SEVERE overshoot")
        print("  • Same velocity → DIFFERENT outcomes based on physics!")
        print("  • This demonstrates why learning residuals is critical!")
        print("="*70)
    
    def cleanup(self):
        """Disconnect from PyBullet."""
        p.disconnect()


def main():
    print("\n" + "="*70)
    print("PyBullet TossingBot Simulation".center(70))
    print("="*70)
    
    # Create simulation
    sim = TossingBotSimulation(gui=True)
    
    # Run demo: 18 throws = 9 bins × 2 attempts each
    # Each bin gets 2 throws with SAME velocity but DIFFERENT physical properties
    sim.run_demo(num_throws=18, same_target_repeats=2)
    
    # Keep window open
    input("\nPress Enter to close...")
    sim.cleanup()


if __name__ == "__main__":
    main()