import mujoco
import mujoco.viewer
import numpy as np
import threading

# Global target (will be dynamically initialized to the robot's starting pose)
target_pose = None

def euler_to_mat(roll, pitch, yaw):
    """Converts Roll-Pitch-Yaw to a 3x3 Rotation Matrix."""
    cx, sx = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cz, sz = np.cos(yaw), np.sin(yaw)
    
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def mat_to_euler(R):
    """Extracts Roll-Pitch-Yaw from a 3x3 Rotation Matrix to initialize safely."""
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    singular = sy < 1e-6
    if not singular:
        x = np.arctan2(R[2,1] , R[2,2])
        y = np.arctan2(-R[2,0], sy)
        z = np.arctan2(R[1,0], R[0,0])
    else:
        x = np.arctan2(-R[1,2], R[1,1])
        y = np.arctan2(-R[2,0], sy)
        z = 0
    return np.array([x, y, z])

def get_angular_error(R_des, R_curr):
    """Calculates the 3D angular error vector between two rotation matrices."""
    R_err = R_des @ R_curr.T
    val = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(val)
    
    if angle < 1e-6:
        return np.zeros(3)
        
    axis = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1]
    ])
    norm = np.linalg.norm(axis)
    if norm < 1e-6:
        return np.zeros(3)
        
    return (axis / norm) * angle

def input_thread():
    """Runs in the background to listen for user input."""
    global target_pose
    print("\n--- Interactive 6D Terminal ---")
    print("Format: X Y Z Roll Pitch Yaw")
    print("Example: 0.5 0.0 0.4 3.14 0.0 0.0\n")
    
    while True:
        try:
            user_input = input(">> Target Pose: ")
            parts = user_input.split()
            
            if len(parts) == 6:
                target_pose = np.array([float(p) for p in parts])
                print(f"   [Accepted] New Target: {target_pose}")
            elif len(parts) > 0:
                print("   [Error] Please enter exactly 6 numbers.")
        except ValueError:
            print("   [Error] Invalid input.")

def main():
    global target_pose
    model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_fr3/scene.xml")
    data = mujoco.MjData(model)
    ee_site_id = model.site("attachment_site").id

    # Run kinematics once to populate initial positions safely
    mujoco.mj_kinematics(model, data)
    
    # Initialize target_pose to the robot's current resting state so it doesn't snap
    init_pos = data.site_xpos[ee_site_id].copy()
    init_mat = data.site_xmat[ee_site_id].reshape(3, 3)
    init_euler = mat_to_euler(init_mat)
    target_pose = np.hstack((init_pos, init_euler))
    print(f"Robot initialized at: {np.round(target_pose, 3)}")

    # NEW: Initialize desired joint positions to the current resting state
    q_des = data.qpos[:7].copy()
    dt = model.opt.timestep

    # Pre-allocate Jacobians
    jac_p = np.zeros((3, model.nv))
    jac_r = np.zeros((3, model.nv))

    threading.Thread(target=input_thread, daemon=True).start()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            # 1. Get current 6D pose
            current_pos = data.site_xpos[ee_site_id]
            current_mat = data.site_xmat[ee_site_id].reshape(3, 3)
            
            # 2. Compute errors
            target_mat = euler_to_mat(target_pose[3], target_pose[4], target_pose[5])
            pos_error = target_pose[:3] - current_pos
            ori_error = get_angular_error(target_mat, current_mat)
            error_6d = np.hstack((pos_error, ori_error))
            
            # 3. Desired Cartesian Velocity
            Kp_cartesian = 5.0
            v_des = Kp_cartesian * error_6d
            
            # 4. Calculate 6x7 Jacobian
            mujoco.mj_jacSite(model, data, jac_p, jac_r, ee_site_id)
            J = np.vstack((jac_p[:, :7], jac_r[:, :7]))
            
            # 5. Damped Least Squares
            lambda_sq = 0.01
            J_pinv = J.T @ np.linalg.inv(J @ J.T + lambda_sq * np.eye(6))
            
            # 6. Map to Joint Velocities & Integrate for Position
            dq_des = J_pinv @ v_des
            q_des += dq_des * dt  # NEW: Integrate to get desired joint positions
            
            # 7. Joint Position Control (PD loop)
            q_current = data.qpos[:7]
            dq_current = data.qvel[:7]
            
            # NEW: Position and velocity gains
            Kp_joint = 400.0  # Stiffness (Proportional gain)
            Kv_joint = 40.0   # Damping (Derivative gain)
            
            # Calculate Torques based on position error AND velocity error
            tau_cmd = Kp_joint * (q_des - q_current) + Kv_joint * (dq_des - dq_current)
            
            # 8. Nullspace damping (Prevents elbow drift)
            nullspace_projector = np.eye(7) - J_pinv @ J
            tau_cmd += nullspace_projector @ (-5.0 * dq_current)
            
            # 9. Apply Torques with clipping
            tau_cmd += data.qfrc_bias[:7]
            data.ctrl[:7] = np.clip(tau_cmd, -80, 80)

            mujoco.mj_step(model, data)
            viewer.sync()

if __name__ == "__main__":
    main()