import os
import h5py
import numpy as np
import json

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.wrappers import VisualizationWrapper

libero_10_task = ["KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5",
                  "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_demo.hdf5",
                  "KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it_demo.hdf5",
                  "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove_demo.hdf5",
                  "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate_demo.hdf5",
                  "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate_demo.hdf5",
                  "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy_demo.hdf5", ]

libero_90_task = ["KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_and_put_the_black_bowl_on_top_of_it_demo.hdf5",
                  "KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE10_put_the_black_bowl_in_the_top_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE10_put_the_butter_at_the_back_in_the_top_drawer_of_the_cabinet_and_close_it_demo.hdf5",
                  "KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet_and_close_it_demo.hdf5",
                  "KITCHEN_SCENE10_put_the_chocolate_pudding_in_the_top_drawer_of_the_cabinet_and_close_it_demo.hdf5",
                  "KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_and_put_the_bowl_in_it_demo.hdf5",
                  "KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE1_put_the_black_bowl_on_the_plate_demo.hdf5",
                  "KITCHEN_SCENE1_put_the_black_bowl_on_top_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE2_open_the_top_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE2_put_the_black_bowl_at_the_back_on_the_plate_demo.hdf5",
                  "KITCHEN_SCENE2_put_the_black_bowl_at_the_front_on_the_plate_demo.hdf5",
                  "KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate_demo.hdf5",
                  "KITCHEN_SCENE2_put_the_middle_black_bowl_on_top_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle_demo.hdf5",
                  "KITCHEN_SCENE2_stack_the_middle_black_bowl_on_the_back_black_bowl_demo.hdf5",
                  "KITCHEN_SCENE3_put_the_frying_pan_on_the_stove_demo.hdf5",
                  "KITCHEN_SCENE3_put_the_moka_pot_on_the_stove_demo.hdf5",
                  "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_frying_pan_on_it_demo.hdf5",
                  "KITCHEN_SCENE3_turn_on_the_stove_demo.hdf5",
                  "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_and_open_the_top_drawer_demo.hdf5",
                  "KITCHEN_SCENE4_close_the_bottom_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE4_put_the_black_bowl_on_top_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE4_put_the_wine_bottle_in_the_bottom_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE4_put_the_wine_bottle_on_the_wine_rack_demo.hdf5",
                  "KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE5_put_the_black_bowl_in_the_top_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE5_put_the_black_bowl_on_the_plate_demo.hdf5",
                  "KITCHEN_SCENE5_put_the_black_bowl_on_top_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE5_put_the_ketchup_in_the_top_drawer_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE6_close_the_microwave_demo.hdf5",
                  "KITCHEN_SCENE6_put_the_yellow_and_white_mug_to_the_front_of_the_white_mug_demo.hdf5",
                  "KITCHEN_SCENE7_open_the_microwave_demo.hdf5",
                  "KITCHEN_SCENE7_put_the_white_bowl_on_the_plate_demo.hdf5",
                  "KITCHEN_SCENE7_put_the_white_bowl_to_the_right_of_the_plate_demo.hdf5",
                  "KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove_demo.hdf5",
                  "KITCHEN_SCENE8_turn_off_the_stove_demo.hdf5",
                  "KITCHEN_SCENE9_put_the_frying_pan_on_the_cabinet_shelf_demo.hdf5",
                  "KITCHEN_SCENE9_put_the_frying_pan_on_top_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf_demo.hdf5",
                  "KITCHEN_SCENE9_put_the_white_bowl_on_top_of_the_cabinet_demo.hdf5",
                  "KITCHEN_SCENE9_turn_on_the_stove_and_put_the_frying_pan_on_it_demo.hdf5",
                  "KITCHEN_SCENE9_turn_on_the_stove_demo.hdf5",
                  "LIVING_ROOM_SCENE1_pick_up_the_alphabet_soup_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE1_pick_up_the_cream_cheese_box_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE1_pick_up_the_ketchup_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE1_pick_up_the_tomato_sauce_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE2_pick_up_the_alphabet_soup_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE2_pick_up_the_butter_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE2_pick_up_the_orange_juice_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE2_pick_up_the_tomato_sauce_and_put_it_in_the_basket_demo.hdf5",
                  "LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE3_pick_up_the_cream_cheese_and_put_it_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE3_pick_up_the_ketchup_and_put_it_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE3_pick_up_the_tomato_sauce_and_put_it_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE4_pick_up_the_black_bowl_on_the_left_and_put_it_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray_demo.hdf5",
                  "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate_demo.hdf5",
                  "LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate_demo.hdf5",
                  "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_demo.hdf5",
                  "LIVING_ROOM_SCENE5_put_the_yellow_and_white_mug_on_the_right_plate_demo.hdf5",
                  "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_left_of_the_plate_demo.hdf5",
                  "LIVING_ROOM_SCENE6_put_the_chocolate_pudding_to_the_right_of_the_plate_demo.hdf5",
                  "LIVING_ROOM_SCENE6_put_the_red_mug_on_the_plate_demo.hdf5",
                  "LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate_demo.hdf5",
                  "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE1_pick_up_the_yellow_and_white_mug_and_place_it_to_the_right_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_left_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_right_compartment_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy_demo.hdf5",
                  "STUDY_SCENE4_pick_up_the_book_in_the_middle_and_place_it_on_the_cabinet_shelf_demo.hdf5",
                  "STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf_demo.hdf5",
                  "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_on_the_cabinet_shelf_demo.hdf5",
                  "STUDY_SCENE4_pick_up_the_book_on_the_right_and_place_it_under_the_cabinet_shelf_demo.hdf5", ]


def create_libero_env(data_set_path):
    with h5py.File(data_set_path, 'r') as f:
        env_meta = json.loads(f["data"].attrs["env_args"])
        env_args = env_meta["env_kwargs"]

    file_name = os.path.basename(data_set_path)
    if file_name in libero_10_task:
        task_suite_name = "libero_10"  # can also choose libero_spatial, libero_object, etc.
    elif file_name in libero_90_task:
        task_suite_name = "libero_90"
    else:
        raise NotImplementedError

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_suite_name]()
    task_names = task_suite.get_task_names()

    task_id = -1
    for index, task_name in enumerate(task_names):
        if task_name in file_name:
            task_id = index
            break
    if task_id == -1:
        raise NotImplementedError
    task = task_suite.get_task(task_id)
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

    # step over the environment
    # env_args["bddl_file_name"] = task_bddl_file
    # env_args["controller"] = env_args["controller_configs"]['type']
    # del env_args["controller_configs"]

    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": 128, "camera_widths": 128}

    env = OffScreenRenderEnv(**env_args)
    env.env = VisualizationWrapper(env.env)
    env.seed(0)

    return env


if __name__ == "__main__":
    """
    k='robot0_joint_pos', v.shape=(7,), v.dtype=dtype('float64')
    k='robot0_joint_pos_cos', v.shape=(7,), v.dtype=dtype('float64')
    k='robot0_joint_pos_sin', v.shape=(7,), v.dtype=dtype('float64')
    k='robot0_joint_vel', v.shape=(7,), v.dtype=dtype('float64')
    k='robot0_eef_pos', v.shape=(3,), v.dtype=dtype('float64')
    k='robot0_eef_quat', v.shape=(4,), v.dtype=dtype('float64')
    k='robot0_gripper_qpos', v.shape=(2,), v.dtype=dtype('float64')
    k='robot0_gripper_qvel', v.shape=(2,), v.dtype=dtype('float64')
    k='robot0_eye_in_hand_image', v.shape=(128, 128, 3), v.dtype=dtype('uint8')
    k='agentview_image', v.shape=(128, 128, 3), v.dtype=dtype('uint8')
    k='chefmate_8_frypan_1_pos', v.shape=(3,), v.dtype=dtype('float64')
    k='chefmate_8_frypan_1_quat', v.shape=(4,), v.dtype=dtype('float64')
    k='chefmate_8_frypan_1_to_robot0_eef_pos', v.shape=(3,), v.dtype=dtype('float64')
    k='chefmate_8_frypan_1_to_robot0_eef_quat', v.shape=(4,), v.dtype=dtype('float32')
    k='moka_pot_1_pos', v.shape=(3,), v.dtype=dtype('float64')
    k='moka_pot_1_quat', v.shape=(4,), v.dtype=dtype('float64')
    k='moka_pot_1_to_robot0_eef_pos', v.shape=(3,), v.dtype=dtype('float64')
    k='moka_pot_1_to_robot0_eef_quat', v.shape=(4,), v.dtype=dtype('float32')
    k='robot0_proprio-state', v.shape=(39,), v.dtype=dtype('float64')
    k='object-state', v.shape=(28,), v.dtype=dtype('float64')
    """

    data_set_path = r'/home/Chen/Workspace/Dataset/libero_100/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it_demo.hdf5'
    # data_set_path = r"/home/Chen/Workspace/Dataset/libero_100/libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_demo.hdf5"
    env = create_libero_env(data_set_path)

    import imageio
    from tqdm import tqdm

    agent_image_list = []
    eye_image_list = []

    with h5py.File(data_set_path, 'r') as f:
        actions = f[r'data/demo_40/actions'][:]
        init_states = f['data/demo_40'].attrs['init_state'][:]
        agentview_image = f[r'data/demo_40/obs/agentview_rgb'][:]
        eye_in_hand_image = f[r'data/demo_40/obs/eye_in_hand_rgb'][:]

    imageio.mimsave(f'libero-test-origin-40-agentview.mp4', agentview_image, fps=20)
    imageio.mimsave(f'libero-test-origin-40-eye-in-hand.mp4', eye_in_hand_image, fps=20)

    env.set_init_state(init_states)
    i = 0
    for action in tqdm(actions):
        i = i + 1
        obs, r, down, info = env.step(action)
        agent_image_list.append(obs['agentview_image'])
        eye_image_list.append(obs['robot0_eye_in_hand_image'])

    imageio.mimsave(f'libero-test-40-agentview.mp4', np.stack(agent_image_list), fps=20)
    imageio.mimsave(f'libero-test-40-eye-in-hand.mp4', np.stack(eye_image_list), fps=20)
