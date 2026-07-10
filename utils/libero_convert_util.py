import argparse
import numpy as np
import copy
import glob

import h5py
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
from scipy.spatial.transform import Rotation as R

from robomimic.config import config_factory

from libero.libero.envs.bddl_base_domain import TASK_MAPPING


def get_bddl_file_name_dict():
    current_path = "/home/Chen/Workspace/github/LIBERO/libero"

    bddl_file_name_dict = {}

    task_names = [
        "libero_goal",
        "libero_10",
        "libero_90",
        "libero_object",
        "libero_spatial",
    ]
    for task_name in task_names:
        for file in glob.glob(
                "%s/libero/bddl_files/%s/*.bddl"
                % (current_path, task_name)
        ):
            if task_name == "libero_10" or task_name == "libero_90":
                bddl_file_name_dict[
                    "chiliocosm/bddl_files/%s/%s" % ("libero_100", file.split("/")[-1])
                    ] = file
            else:
                bddl_file_name_dict[
                    "chiliocosm/bddl_files/%s/%s" % (task_name, file.split("/")[-1])
                    ] = file

    bddl_file_name_dict_correct = {
        "chiliocosm/bddl_files/libero_goal/open_the_middle_layer_of_the_drawer.bddl": "%s/libero/bddl_files/libero_goal/open_the_middle_drawer_of_the_cabinet.bddl"
                                                                                      % (current_path),
        "chiliocosm/bddl_files/libero_goal/open_the_top_layer_of_the_drawer_and_put_the_bowl_inside.bddl": "%s/libero/bddl_files/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.bddl"
                                                                                                           % (
                                                                                                               current_path),
        "chiliocosm/bddl_files/libero_goal/put_the_cream_cheese_on_the_bowl.bddl": "%s/libero/bddl_files/libero_goal/put_the_cream_cheese_in_the_bowl.bddl"
                                                                                   % (current_path),
        "chiliocosm/bddl_files/libero_goal/put_the_bowl_on_the_top_of_the_drawer.bddl": "%s/libero/bddl_files/libero_goal/put_the_bowl_on_top_of_the_cabinet.bddl"
                                                                                        % (current_path),
        "chiliocosm/bddl_files/libero_goal/put_the_wine_bottle_on_the_top_of_the_drawer.bddl": "%s/libero/bddl_files/libero_goal/put_the_wine_bottle_on_top_of_the_cabinet.bddl"
                                                                                               % (current_path),
        "chiliocosm/bddl_files/libero_100_debug/STUDY_TABLETOP_SCENE1_pick_up_the_book_and_place_it_in_the_back_of_the_caddy.bddl": "%s/libero/bddl_files/libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.bddl"
                                                                                                                                    % (
                                                                                                                                        current_path),
        "chiliocosm/bddl_files/libero_100/KITCHEN_SCENE2_put_the_black_bowl_in_the_middle_on_the_plate.bddl": "%s/libero/bddl_files/libero_90/KITCHEN_SCENE2_put_the_middle_black_bowl_on_the_plate.bddl"
                                                                                                              % (
                                                                                                                  current_path),
        "chiliocosm/bddl_files/libero_100/KITCHEN_SCENE2_stack_the_black_bowl_in_the_middle_on_the_black_bowl_at_the_front.bddl": "%s/libero/bddl_files/libero_90/KITCHEN_SCENE2_stack_the_black_bowl_at_the_front_on_the_black_bowl_in_the_middle.bddl"
                                                                                                                                  % (
                                                                                                                                      current_path),
        "chiliocosm/bddl_files/libero_100_debug/KITCHEN_TABLETOP_SCENE9_put_the_frypan_into_the_bottom_layer_of_the_cabinet.bddl": "%s/libero/bddl_files/libero_90/KITCHEN_SCENE9_put_the_frying_pan_under_the_cabinet_shelf.bddl"
                                                                                                                                   % (
                                                                                                                                       current_path),
        "chiliocosm/bddl_files/libero_100/STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_of_the_caddy.bddl": "%s/libero/bddl_files/libero_90/STUDY_SCENE3_pick_up_the_book_and_place_it_in_the_front_compartment_of_the_caddy.bddl"
                                                                                                                      % (
                                                                                                                          current_path),
        "chiliocosm/bddl_files/libero_100/STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_compartment_of_the_caddy.bddl": "%s/libero/bddl_files/libero_90/STUDY_SCENE3_pick_up_the_red_mug_and_place_it_to_the_right_of_the_caddy.bddl"
                                                                                                                                     % (
                                                                                                                                         current_path),
        "chiliocosm/bddl_files/libero_100/STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_compartment_of_the_caddy.bddl": "%s/libero/bddl_files/libero_90/STUDY_SCENE3_pick_up_the_white_mug_and_place_it_to_the_right_of_the_caddy.bddl"
                                                                                                                                       % (
                                                                                                                                           current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_alphabet_soup_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
                                                                                                      % (current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_bbq_sauce_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_bbq_sauce_and_place_it_in_the_basket.bddl"
                                                                                                  % (current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_butter_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_butter_and_place_it_in_the_basket.bddl"
                                                                                               % (current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_chocolate_pudding_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_chocolate_pudding_and_place_it_in_the_basket.bddl"
                                                                                                          % (
                                                                                                              current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_cream_cheese_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_cream_cheese_and_place_it_in_the_basket.bddl"
                                                                                                     % (current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_ketchup_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.bddl"
                                                                                                % (current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_milk_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_milk_and_place_it_in_the_basket.bddl"
                                                                                             % (current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_orange_juice_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_orange_juice_and_place_it_in_the_basket.bddl"
                                                                                                     % (current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_salad_dressing_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_salad_dressing_and_place_it_in_the_basket.bddl"
                                                                                                       % (current_path),
        "chiliocosm/bddl_files/libero_object/pick_the_tomato_sauce_and_place_it_in_the_basket.bddl": "%s/libero/bddl_files/libero_object/pick_up_the_tomato_sauce_and_place_it_in_the_basket.bddl"
                                                                                                     % (current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate.bddl"
                                                                                                                                           % (
                                                                                                                                               current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_from_table_center_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate.bddl"
                                                                                                                           % (
                                                                                                                               current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_in_the_top_layer_of_the_wooden_cabinet_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate.bddl"
                                                                                                                                                % (
                                                                                                                                                    current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_next_to_the_cookies_box_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate.bddl"
                                                                                                                                 % (
                                                                                                                                     current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_next_to_the_plate_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate.bddl"
                                                                                                                           % (
                                                                                                                               current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.bddl"
                                                                                                                             % (
                                                                                                                                 current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_on_the_cookies_box_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate.bddl"
                                                                                                                            % (
                                                                                                                                current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_on_the_ramekin_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate.bddl"
                                                                                                                        % (
                                                                                                                            current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_on_the_stove_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate.bddl"
                                                                                                                      % (
                                                                                                                          current_path),
        "chiliocosm/bddl_files/libero_spatial/pick_the_akita_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate.bddl": "%s/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate.bddl"
                                                                                                                               % (
                                                                                                                                   current_path),
    }

    for k, v in bddl_file_name_dict_correct.items():
        assert v in bddl_file_name_dict.values()
        bddl_file_name_dict[k] = v

    return bddl_file_name_dict


class RobomimicAbsoluteActionConverter:
    def __init__(self, dataset_path, algo_name='bc'):
        # default BC config
        config = config_factory(algo_name=algo_name)

        # read config to set up metadata for observation modalities (e.g. detecting rgb observations)
        # must ran before create dataset
        ObsUtils.initialize_obs_utils_with_config(config)

        bddl_file_name_dict = get_bddl_file_name_dict()
        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
        if env_meta["bddl_file"] not in bddl_file_name_dict.values():
            print("convert bddl filename")
            print(env_meta["bddl_file"])
            print(env_meta["env_kwargs"]["bddl_file_name"])
            env_meta["bddl_file"] = bddl_file_name_dict[env_meta["bddl_file"]]
            env_meta["env_kwargs"]["bddl_file_name"] = env_meta["bddl_file"]

        abs_env_meta = copy.deepcopy(env_meta)
        abs_env_meta['env_kwargs']['controller_configs']['control_delta'] = False

        env = EnvUtils.create_env_from_metadata(
            env_meta=env_meta,
            render=False,
            render_offscreen=False,
            use_image_obs=False,
        )
        assert len(env.env.robots) in (1, 2)

        abs_env = EnvUtils.create_env_from_metadata(
            env_meta=abs_env_meta,
            render=False,
            render_offscreen=False,
            use_image_obs=False,
        )
        assert not abs_env.env.robots[0].controller.use_delta

        self.env = env
        self.abs_env = abs_env
        self.file = h5py.File(dataset_path, 'r')

    def __len__(self):
        return len(self.file['data'])

    def convert_actions(self,
                        states: np.ndarray,
                        actions: np.ndarray) -> np.ndarray:
        """
        Given state and delta action sequence
        generate equivalent goal position and orientation for each step
        keep the original gripper action intact.
        """
        # in case of multi robot
        # reshape (N,14) to (N,2,7)
        # or (N,7) to (N,1,7)
        stacked_actions = actions.reshape(*actions.shape[:-1], -1, 7)

        env = self.env
        # generate abs actions
        action_goal_pos = np.zeros(
            stacked_actions.shape[:-1] + (3,),
            dtype=stacked_actions.dtype)
        action_goal_ori = np.zeros(
            stacked_actions.shape[:-1] + (3,),
            dtype=stacked_actions.dtype)
        action_gripper = stacked_actions[..., [-1]]
        for i in range(len(states)):
            _ = env.reset_to({'states': states[i]})

            # taken from robot_env.py L#454
            for idx, robot in enumerate(env.env.robots):
                # run controller goal generator
                robot.control(stacked_actions[i, idx], policy_step=True)

                # read pos and ori from robots
                controller = robot.controller
                action_goal_pos[i, idx] = controller.goal_pos
                action_goal_ori[i, idx] = R.from_matrix(
                    controller.goal_ori).as_rotvec()

        stacked_abs_actions = np.concatenate([
            action_goal_pos,
            action_goal_ori,
            action_gripper
        ], axis=-1)
        abs_actions = stacked_abs_actions.reshape(actions.shape)
        return abs_actions

    def convert_idx(self, idx):
        file = self.file
        demo = file[f'data/demo_{idx}']
        # input
        states = demo['states'][:]
        actions = demo['actions'][:]

        # generate abs actions
        abs_actions = self.convert_actions(states, actions)
        return abs_actions

    def convert_and_eval_idx(self, idx):
        env = self.env
        abs_env = self.abs_env
        file = self.file
        # first step have high error for some reason, not representative
        eval_skip_steps = 1

        demo = file[f'data/demo_{idx}']
        # input
        states = demo['states'][:]
        actions = demo['actions'][:]

        # generate abs actions
        abs_actions = self.convert_actions(states, actions)

        # verify
        robot0_eef_pos = demo['obs']['ee_pos'][:]
        robot0_eef_ori = demo['obs']['ee_ori'][:]
        robot0_eef_quat = R.from_rotvec(robot0_eef_ori).as_quat()

        delta_error_info = self.evaluate_rollout_error(
            env, states, actions, robot0_eef_pos, robot0_eef_quat,
            metric_skip_steps=eval_skip_steps)
        abs_error_info = self.evaluate_rollout_error(
            abs_env, states, abs_actions, robot0_eef_pos, robot0_eef_quat,
            metric_skip_steps=eval_skip_steps)

        info = {
            'delta_max_error': delta_error_info,
            'abs_max_error': abs_error_info
        }
        return abs_actions, info

    @staticmethod
    def evaluate_rollout_error(env,
                               states, actions,
                               robot0_eef_pos,
                               robot0_eef_quat,
                               metric_skip_steps=1):
        # first step have high error for some reason, not representative

        # evaluate abs actions
        rollout_next_states = list()
        rollout_next_eef_pos = list()
        rollout_next_eef_quat = list()
        obs = env.reset_to({'states': states[0]})
        for i in range(len(states)):
            obs = env.reset_to({'states': states[i]})
            obs, reward, done, info = env.step(actions[i])
            obs = env.get_observation()
            rollout_next_states.append(env.get_state()['states'])
            rollout_next_eef_pos.append(obs['robot0_eef_pos'])
            rollout_next_eef_quat.append(obs['robot0_eef_quat'])
        rollout_next_states = np.array(rollout_next_states)
        rollout_next_eef_pos = np.array(rollout_next_eef_pos)
        rollout_next_eef_quat = np.array(rollout_next_eef_quat)

        next_state_diff = states[1:] - rollout_next_states[:-1]
        max_next_state_diff = np.max(np.abs(next_state_diff[metric_skip_steps:]))

        next_eef_pos_diff = robot0_eef_pos[1:] - rollout_next_eef_pos[:-1]
        next_eef_pos_dist = np.linalg.norm(next_eef_pos_diff, axis=-1)
        max_next_eef_pos_dist = next_eef_pos_dist[metric_skip_steps:].max()

        next_eef_rot_diff = R.from_quat(robot0_eef_quat[1:]) \
                            * R.from_quat(rollout_next_eef_quat[:-1]).inv()
        next_eef_rot_dist = next_eef_rot_diff.magnitude()
        max_next_eef_rot_dist = next_eef_rot_dist[metric_skip_steps:].max()

        info = {
            'state': max_next_state_diff,
            'pos': max_next_eef_pos_dist,
            'rot': max_next_eef_rot_dist
        }
        return info


def main(args):
    dataset_path = args.input_file
    conver = RobomimicAbsoluteActionConverter(dataset_path=dataset_path)

    with h5py.File(dataset_path, 'r') as f:
        for i in range(len(f['data'])):
            print(f"{i=}")
            abs_action, info = conver.convert_and_eval_idx(i)
            # print(f"{abs_action=}")
            print(f"{info=}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', '--input_file', required=True)
    # parser.add_argument('-o', '--output_file', required=True)

    args = parser.parse_args()
    main(args)
