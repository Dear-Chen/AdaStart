import numpy as np
import math


class EMA(object):
    def __init__(self, horizon_length, use_uncertainty=False):
        """
        horizon_length: 预测的长度
        use_uncertainty: 是否使用不确定性
        """
        self.horizon_length = horizon_length
        self.use_uncertainty = use_uncertainty
        self.action_history = []
        if self.use_uncertainty:
            self.uncertainty_history = []

        self.m = 1.0 / self.horizon_length
        self.ema_array = np.array([math.exp(-self.m * i) for i in range(self.horizon_length)])

    def __call__(self, actions, uncertainty=None, no_ema=False):
        """
        action: 机器人动作
        uncertainty: 不确定性
        no_ema: 不使用ema，直接返回第一个值
        """
        if no_ema:
            return actions[0]

        predict_horizon, action_dim = actions.shape
        assert predict_horizon >= self.horizon_length

        self.action_history.insert(0, actions)
        if self.use_uncertainty:
            self.uncertainty_history.append(uncertainty)
        if len(self.action_history) > self.horizon_length:
            self.action_history.pop(-1)
            if self.use_uncertainty:
                self.uncertainty_history.pop(-1)

        action_list = []
        for index_action_history, action in enumerate(self.action_history):
            action_list.append(action[index_action_history])

        action_nplist = np.array(action_list)

        ema_a = self.ema_array[0:len(self.action_history)]
        ema_a_sum = sum(ema_a)
        ema_a = np.array(ema_a) / ema_a_sum

        if self.use_uncertainty:
            # uncertainly 正值，越大越不确定
            k = 1
            # 归一化第1轮
            ema_u = [k * i for i in self.uncertainty_history]
            ema_u_sum = sum(ema_u)
            ema_u = np.array(ema_u) / ema_u_sum
            # 归一化第2轮
            ema_u = np.exp(-ema_u)
            ema_u_sum = sum(ema_u)
            ema_u = np.array(ema_u) / ema_u_sum
        else:
            ema_u = np.ones_like(ema_a)

        ema = ema_a * ema_u
        ema = ema / sum(ema)

        output_action = action_nplist * ema[:, np.newaxis]
        output_action = np.sum(output_action, axis=0)

        return output_action


if __name__ == '__main__':
    ema_action = EMA(3, use_uncertainty=True)

    a = ema_action(np.random.rand(3, 4), uncertainty=0.5)
    print(a)
    a = ema_action(np.random.rand(3, 4), uncertainty=0.1)
    print(a)
    a = ema_action(np.random.rand(3, 4), uncertainty=0.2)
    print(a)
    for i in range(10):
        a = ema_action(np.random.rand(3, 4), uncertainty=0.2)
        print(a)
