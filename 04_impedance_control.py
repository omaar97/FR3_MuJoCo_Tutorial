# 03_impedance_control.py
import mujoco
import mujoco.viewer
import numpy as np
import threading
import time

# Global variables to be dynamically updated
# Format: [x, y, z, K, D, Fx, Fy, Fz]
params = {
    'target_pos': np.array([0.5, 0.0, 0.5]),
    'K': 500.0,
    'D': 20.0,
    'ext_force': np.zeros(3)
}

def input_thread():
    global params
    print("\n--- Interactive Impedance Control ---")
    print("Format: x y z K D Fx Fy Fz")
    print("Example: 0.4 0.1 0.5 600 30 0 0 -10")
    
    while True:
        try:
            user_in = input("> ")
            values = list(map(float, user_in.strip().split()))
            if len(values) == 8:
                params['target_pos'] = np.array(values[0:3])
                params['K'] = values[3]
                params['D'] = values[4]
                params['ext_force'] = np.array(values[5:8])
                print("Parameters updated successfully.")
            else:
                print("Error: Please enter exactly 8 values.")
        except Exception as e:
            pass

# def controller(model, data):
#     # 1. Use the attachment site for kinematics
#     ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
#     ee_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "link7")
    
#     # Apply user-defined external force to the body
#     data.xfrc_applied[ee_body_id, :3] = params['ext_force']
    
#     # 2. Get Jacobian and SLICE IT for the 7 arm joints!
#     jacp = np.zeros((3, model.nv))
#     mujoco.mj_jacSite(model, data, jacp, None, ee_site_id)
#     J_arm = jacp[:, :7]  # Now it is a safe 3x7 matrix
    
#     # Get current position and velocity using the Site
#     current_pos = data.site_xpos[ee_site_id]
#     current_vel = J_arm @ data.qvel[:7] # (3x7) @ (7,) = 3-element vector
    
#     # 3. Cartesian Errors
#     pos_error = params['target_pos'] - current_pos
#     vel_error = np.zeros(3) - current_vel # Assuming desired velocity is 0
    
#     # 4. Cartesian Task Force: F_task = K*x_err + D*v_err
#     F_task = params['K'] * pos_error + params['D'] * vel_error
    
#     # 5. Map Cartesian force to Joint Torques: tau = J^T * F_task
#     tau_task = J_arm.T @ F_task # (7x3) @ (3,) = 7-element vector
    
#     # 6. Apply torques with gravity/coriolis compensation
#     data.ctrl[:7] = tau_task + data.qfrc_bias[:7]

def controller(model, data):
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    
    # 1. Pre-allocate and get Jacobians
    # (Adding jacr to prevent any silent compatibility crashes in older bindings)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv)) 
    mujoco.mj_jacSite(model, data, jacp, jacr, ee_site_id)
    
    J_arm = jacp[:, :7]  # Safe 3x7 matrix
    
    # 2. Get cartesian state at the exact TCP site
    current_pos = data.site_xpos[ee_site_id]
    current_vel = J_arm @ data.qvel[:7] 
    
    # 3. Cartesian Errors
    pos_error = params['target_pos'] - current_pos
    vel_error = np.zeros(3) - current_vel 
    
    # 4. Calculate Virtual Spring Force
    F_spring = params['K'] * pos_error + params['D'] * vel_error
    
    # 5. INJECT EXTERNAL FORCE MATHEMATICALLY
    # This combines the spring resistance with your simulated push
    F_total = F_spring + params['ext_force']
    
    # 6. Map total Cartesian force to Joint Torques
    tau_task = J_arm.T @ F_total 
    
    # 7. Apply torques with gravity/coriolis compensation
    data.ctrl[:7] = tau_task + data.qfrc_bias[:7]
    
def main():
    model = mujoco.MjModel.from_xml_path("mujoco_menagerie/franka_fr3/scene.xml")
    data = mujoco.MjData(model)
    
    # Move out of the vertical singularity into a bent-elbow pose
    data.qpos[:7] = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785]
    mujoco.mj_kinematics(model, data)
    
    # Set the initial target to exactly where the robot spawned to prevent snapping
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    params['target_pos'] = data.site_xpos[ee_site_id].copy()
    print(f"Robot initialized at target: {np.round(params['target_pos'], 3)}")

    # Set the custom control loop
    mujoco.set_mjcb_control(controller)
    
    threading.Thread(target=input_thread, daemon=True).start()
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

if __name__ == "__main__":
    main()